"""Geometry utilities for trajectory and bounding box operations"""

import torch
import numpy as np


def transform_points(points, transform_matrix):
    """Transform 3D points using 4x4 transformation matrix"""
    if isinstance(points, np.ndarray):
        points = torch.from_numpy(points).float()
    if isinstance(transform_matrix, np.ndarray):
        transform_matrix = torch.from_numpy(transform_matrix).float()
    
    # Add homogeneous coordinate
    ones = torch.ones(points.shape[0], 1, device=points.device)
    points_homo = torch.cat([points, ones], dim=1)
    
    # Apply transformation
    transformed = (transform_matrix @ points_homo.T).T
    return transformed[:, :3]


def rotate_points(points, angle):
    """Rotate 2D points by angle (in radians)"""
    if isinstance(points, np.ndarray):
        points = torch.from_numpy(points).float()
    if isinstance(angle, np.ndarray):
        angle = torch.from_numpy(angle).float()
    
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    
    rotation_matrix = torch.stack([
        torch.stack([cos_a, -sin_a], dim=-1),
        torch.stack([sin_a, cos_a], dim=-1)
    ], dim=-2)
    
    if len(points.shape) == 2:
        return torch.matmul(points, rotation_matrix)
    else:
        return torch.matmul(points, rotation_matrix.unsqueeze(0))


def compute_heading(points):
    """Compute heading angle from trajectory points"""
    if len(points.shape) == 2:
        # Single trajectory
        dx = points[1:, 0] - points[:-1, 0]
        dy = points[1:, 1] - points[:-1, 1]
        headings = torch.atan2(dy, dx)
        # Pad with first heading
        headings = torch.cat([headings[:1], headings])
        return headings
    else:
        # Batch of trajectories
        dx = points[:, 1:, 0] - points[:, :-1, 0]
        dy = points[:, 1:, 1] - points[:, :-1, 1]
        headings = torch.atan2(dy, dx)
        headings = torch.cat([headings[:, :1], headings], dim=1)
        return headings


def check_collision(trajectory1, trajectory2, agent_sizes1, agent_sizes2):
    """Check for collisions between two trajectories"""
    # Simple axis-aligned bounding box collision check
    # trajectory: [T, 2] (x, y positions)
    # agent_sizes: [2] (width, length)
    
    T = trajectory1.shape[0]
    collisions = torch.zeros(T, dtype=torch.bool, device=trajectory1.device)
    
    for t in range(T):
        pos1 = trajectory1[t]
        pos2 = trajectory2[t]
        size1 = agent_sizes1
        size2 = agent_sizes2
        
        # Check AABB collision
        min_dist = (size1 + size2) / 2.0
        actual_dist = torch.norm(pos1 - pos2)
        collisions[t] = actual_dist < min_dist
    
    return collisions.any()


def compute_displacement_error(predicted, ground_truth):
    """Compute displacement error between predicted and ground truth trajectories"""
    # predicted, ground_truth: [T, 2] or [B, T, 2]
    return torch.norm(predicted - ground_truth, dim=-1)


def compute_final_displacement_error(predicted, ground_truth):
    """Compute final displacement error"""
    if len(predicted.shape) == 2:
        return torch.norm(predicted[-1] - ground_truth[-1])
    else:
        return torch.norm(predicted[:, -1] - ground_truth[:, -1], dim=-1)

