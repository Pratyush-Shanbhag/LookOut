"""Evaluation metrics for detection, forecasting, and planning"""

import torch
import numpy as np


def compute_map(detections, ground_truth, iou_threshold=0.5):
    """Compute mean Average Precision for object detection"""
    # Simplified mAP computation
    # In practice, this would use proper COCO-style evaluation
    if len(detections) == 0:
        return 0.0
    
    ious = compute_iou_batch(detections, ground_truth)
    max_ious, matched_indices = ious.max(dim=1)
    
    tp = (max_ious >= iou_threshold).sum().float()
    fp = (max_ious < iou_threshold).sum().float()
    fn = (len(ground_truth) - (matched_indices.unique() >= 0).sum()).float()
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    
    # Simplified AP (would need proper PR curve integration)
    ap = precision if recall > 0 else 0.0
    return ap.item()


def compute_iou_batch(boxes1, boxes2):
    """Compute IoU between two sets of bounding boxes"""
    # boxes: [N, 7] (x, y, z, w, l, h, yaw) or [N, 4] for 2D
    # Simplified 2D IoU computation
    if boxes1.shape[1] == 7:
        boxes1 = boxes1[:, [0, 1, 3, 4, 6]]  # x, y, w, l, yaw
        boxes2 = boxes2[:, [0, 1, 3, 4, 6]]
    
    # For simplicity, use axis-aligned approximation
    # Full implementation would handle rotated boxes
    x1_min = boxes1[:, 0] - boxes1[:, 2] / 2
    x1_max = boxes1[:, 0] + boxes1[:, 2] / 2
    y1_min = boxes1[:, 1] - boxes1[:, 3] / 2
    y1_max = boxes1[:, 1] + boxes1[:, 3] / 2
    
    x2_min = boxes2[:, 0] - boxes2[:, 2] / 2
    x2_max = boxes2[:, 0] + boxes2[:, 2] / 2
    y2_min = boxes2[:, 1] - boxes2[:, 3] / 2
    y2_max = boxes2[:, 1] + boxes2[:, 3] / 2
    
    inter_x_min = torch.max(x1_min.unsqueeze(1), x2_min.unsqueeze(0))
    inter_x_max = torch.min(x1_max.unsqueeze(1), x2_max.unsqueeze(0))
    inter_y_min = torch.max(y1_min.unsqueeze(1), y2_min.unsqueeze(0))
    inter_y_max = torch.min(y1_max.unsqueeze(1), y2_max.unsqueeze(0))
    
    inter_area = torch.clamp(inter_x_max - inter_x_min, min=0) * \
                 torch.clamp(inter_y_max - inter_y_min, min=0)
    
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    
    union_area = area1.unsqueeze(1) + area2.unsqueeze(0) - inter_area
    iou = inter_area / (union_area + 1e-8)
    
    return iou


def compute_sade(predicted, ground_truth):
    """Compute Scene Average Displacement Error (SADE)"""
    # predicted: [S, A, T, 2] - S samples, A agents, T timesteps, 2D position
    # ground_truth: [A, T, 2]
    
    if len(predicted.shape) == 4:
        S, A, T, _ = predicted.shape
        # Compute min SADE across samples
        errors = torch.norm(predicted - ground_truth.unsqueeze(0), dim=-1)  # [S, A, T]
        min_errors = errors.min(dim=0)[0]  # [A, T]
        sade = min_errors.mean()
        return sade
    else:
        # Single sample case
        errors = torch.norm(predicted - ground_truth, dim=-1)
        return errors.mean()


def compute_sasd(predicted, ground_truth):
    """Compute Scene Average Scale Displacement (SASD)"""
    # Measures diversity of predictions
    if len(predicted.shape) == 4:
        S, A, T, _ = predicted.shape
        # Compute pairwise distances between samples
        pred_flat = predicted.reshape(S, A * T, 2)
        distances = []
        for i in range(S):
            for j in range(i + 1, S):
                dist = torch.norm(pred_flat[i] - pred_flat[j], dim=-1)
                distances.append(dist)
        if len(distances) > 0:
            sasd = torch.stack(distances).mean()
        else:
            sasd = torch.tensor(0.0)
        return sasd
    else:
        return torch.tensor(0.0)


def compute_collision_rate(ego_trajectory, other_trajectories, agent_sizes):
    """Compute collision rate for planning"""
    # ego_trajectory: [T, 2]
    # other_trajectories: [A, T, 2] or [S, A, T, 2]
    # agent_sizes: [A+1, 2] (including ego)
    
    if len(other_trajectories.shape) == 3:
        A, T, _ = other_trajectories.shape
        collisions = 0
        for a in range(A):
            if check_collision(ego_trajectory, other_trajectories[a], 
                             agent_sizes[0], agent_sizes[a+1]):
                collisions += 1
        return collisions / A
    else:
        # Multiple samples case
        S, A, T, _ = other_trajectories.shape
        collisions = 0
        for s in range(S):
            for a in range(A):
                if check_collision(ego_trajectory, other_trajectories[s, a], 
                                 agent_sizes[0], agent_sizes[a+1]):
                    collisions += 1
        return collisions / (S * A)


def check_collision(traj1, traj2, size1, size2):
    """Check if two trajectories collide"""
    dists = torch.norm(traj1 - traj2, dim=-1)
    min_dist = (size1.sum() + size2.sum()) / 4.0
    return (dists < min_dist).any()

