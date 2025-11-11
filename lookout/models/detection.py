"""3D Voxel-based Object Detection from LiDAR Point Clouds"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VoxelFeatureExtractor(nn.Module):
    """Extract features from voxelized point clouds"""
    
    def __init__(self, in_channels=4, out_channels=64):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(32)
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, padding=1, stride=2)
        self.bn2 = nn.BatchNorm3d(64)
        self.conv3 = nn.Conv3d(64, out_channels, kernel_size=3, padding=1, stride=2)
        self.bn3 = nn.BatchNorm3d(out_channels)
        
    def forward(self, voxel_features, voxel_coords):
        """Extract features from voxels"""
        # voxel_features: [N, C] - features for each voxel
        # voxel_coords: [N, 4] - (batch_idx, x, y, z) coordinates
        
        # For simplicity, we'll use dense 3D convolution
        # In practice, sparse convolutions would be more efficient
        x = F.relu(self.bn1(self.conv1(voxel_features)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        return x


class VoxelDetector(nn.Module):
    """3D Object Detection Module for Vehicles, Pedestrians, and Bicyclists"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        det_cfg = config['model']['detection']
        
        self.voxel_size = det_cfg['voxel_size']
        self.point_cloud_range = det_cfg['point_cloud_range']
        self.num_classes = det_cfg['num_classes']
        
        # Feature extraction
        self.voxel_extractor = VoxelFeatureExtractor(in_channels=4, out_channels=128)
        
        # Backbone (simplified ResNet-like)
        self.backbone = self._make_backbone(128, 256)
        
        # Detection head
        self.cls_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, self.num_classes, 1)
        )
        
        self.reg_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 7, 1)  # x, y, z, w, l, h, yaw
        )
        
    def _make_backbone(self, in_channels, out_channels):
        """Create backbone network"""
        layers = []
        # Downsample to BEV (bird's eye view)
        layers.append(nn.Conv2d(in_channels, 128, 3, padding=1))
        layers.append(nn.BatchNorm2d(128))
        layers.append(nn.ReLU())
        layers.append(nn.Conv2d(128, out_channels, 3, padding=1, stride=2))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU())
        layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU())
        return nn.Sequential(*layers)
    
    def voxelize_points(self, points):
        """Convert point cloud to voxel representation"""
        # points: [N, 4] - (x, y, z, intensity)
        device = points.device
        pc_range = torch.tensor(self.point_cloud_range, device=device)
        voxel_size = torch.tensor(self.voxel_size, device=device)
        
        # Clip points to range
        mask = (points[:, 0] >= pc_range[0]) & (points[:, 0] < pc_range[3]) & \
               (points[:, 1] >= pc_range[1]) & (points[:, 1] < pc_range[4]) & \
               (points[:, 2] >= pc_range[2]) & (points[:, 2] < pc_range[5])
        points = points[mask]
        
        # Compute voxel coordinates
        voxel_coords = ((points[:, :3] - pc_range[:3]) / voxel_size).long()
        
        # Create voxel grid
        grid_size = ((pc_range[3:] - pc_range[:3]) / voxel_size).long()
        
        # Aggregate points in each voxel (mean pooling)
        voxel_dict = {}
        for i in range(len(points)):
            coord = tuple(voxel_coords[i].cpu().numpy())
            if coord not in voxel_dict:
                voxel_dict[coord] = []
            voxel_dict[coord].append(points[i])
        
        # Create voxel features
        voxel_features = []
        voxel_coords_list = []
        for coord, pts in voxel_dict.items():
            voxel_features.append(torch.stack(pts).mean(dim=0))
            voxel_coords_list.append(torch.tensor(coord, device=device))
        
        if len(voxel_features) == 0:
            # Return empty tensors
            return torch.zeros(0, 4, device=device), torch.zeros(0, 3, device=device, dtype=torch.long)
        
        voxel_features = torch.stack(voxel_features)
        voxel_coords = torch.stack(voxel_coords_list)
        
        return voxel_features, voxel_coords
    
    def forward(self, point_clouds):
        """
        Forward pass
        Args:
            point_clouds: List of point clouds, each [N, 4] (x, y, z, intensity)
        Returns:
            detections: List of detections, each [M, 8] (x, y, z, w, l, h, yaw, class)
            features: List of feature maps for each batch
        """
        batch_size = len(point_clouds)
        all_features = []
        all_detections = []
        
        for b in range(batch_size):
            points = point_clouds[b]
            
            # Voxelize
            voxel_features, voxel_coords = self.voxelize_points(points)
            
            if len(voxel_features) == 0:
                all_detections.append(torch.zeros(0, 8, device=points.device))
                all_features.append(None)
                continue
            
            # Extract features (simplified - in practice would use sparse convolutions)
            # For now, create dense grid
            pc_range = torch.tensor(self.point_cloud_range, device=points.device)
            voxel_size = torch.tensor(self.voxel_size, device=points.device)
            grid_size = ((pc_range[3:] - pc_range[:3]) / voxel_size).long()
            
            # Create dense feature grid (simplified)
            # In practice, use sparse convolutions for efficiency
            dense_features = torch.zeros(1, 4, grid_size[2], grid_size[1], grid_size[0], 
                                        device=points.device)
            
            # Place voxel features
            for i, coord in enumerate(voxel_coords):
                if (coord >= 0).all() and (coord < grid_size).all():
                    dense_features[0, :, coord[2], coord[1], coord[0]] = voxel_features[i]
            
            # Extract features
            x = dense_features.squeeze(0)  # [C, Z, Y, X]
            x = self.voxel_extractor(x.unsqueeze(0))  # [1, C, Z', Y', X']
            
            # Project to BEV (take max along Z dimension)
            bev_features = x.max(dim=2)[0]  # [1, C, Y', X']
            
            # Backbone
            features = self.backbone(bev_features)  # [1, 256, Y'', X'']
            
            # Detection heads
            cls_logits = self.cls_head(features)  # [1, num_classes, Y'', X'']
            reg_pred = self.reg_head(features)  # [1, 7, Y'', X'']
            
            # Post-process detections (simplified NMS)
            detections = self._post_process(cls_logits, reg_pred, pc_range, voxel_size)
            
            all_detections.append(detections)
            all_features.append(features.squeeze(0))
        
        return all_detections, all_features
    
    def _post_process(self, cls_logits, reg_pred, pc_range, voxel_size):
        """Post-process detection outputs"""
        # cls_logits: [1, num_classes, H, W]
        # reg_pred: [1, 7, H, W]
        
        B, C, H, W = cls_logits.shape
        
        # Get class probabilities
        cls_probs = F.softmax(cls_logits, dim=1)  # [1, num_classes, H, W]
        max_probs, class_ids = cls_probs.max(dim=1)  # [1, H, W]
        
        # Filter by confidence threshold
        threshold = 0.3
        mask = max_probs > threshold
        
        if not mask.any():
            return torch.zeros(0, 8, device=cls_logits.device)
        
        # Get detections
        y_indices, x_indices = torch.where(mask[0])
        num_dets = len(y_indices)
        
        detections = torch.zeros(num_dets, 8, device=cls_logits.device)
        
        for i, (y, x) in enumerate(zip(y_indices, x_indices)):
            # Get class
            detections[i, 7] = class_ids[0, y, x].float()
            
            # Get regression
            reg = reg_pred[0, :, y, x]
            
            # Convert from grid coordinates to world coordinates
            # Simplified: assume reg contains offsets
            grid_size = ((pc_range[3:] - pc_range[:3]) / voxel_size).long()
            scale = (pc_range[3:] - pc_range[:3]) / grid_size.float()
            
            world_x = x.float() * scale[0] + pc_range[0]
            world_y = y.float() * scale[1] + pc_range[1]
            
            detections[i, 0] = world_x + reg[0]  # x
            detections[i, 1] = world_y + reg[1]  # y
            detections[i, 2] = reg[2]  # z
            detections[i, 3] = torch.exp(reg[3])  # w (log space)
            detections[i, 4] = torch.exp(reg[4])  # l (log space)
            detections[i, 5] = torch.exp(reg[5])  # h (log space)
            detections[i, 6] = reg[6]  # yaw
        
        return detections

