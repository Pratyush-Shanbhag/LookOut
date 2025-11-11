"""Unit tests for core LookOut components"""

import torch
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from lookout.models.detection import VoxelDetector
from lookout.models.forecasting import DiverseForecaster
from lookout.models.scoring import ScenarioScorer
from lookout.models.planning import ContingencyPlanner
from lookout.models.lookout import LookOut


def test_detection():
    """Test detection module"""
    print("Testing Detection Module...")
    config = {
        'model': {
            'detection': {
                'voxel_size': [0.2, 0.2, 0.4],
                'point_cloud_range': [-40.0, -40.0, -3.0, 40.0, 40.0, 3.0],
                'num_classes': 3,
                'backbone': 'resnet',
                'neck': 'fpn'
            }
        }
    }
    
    detector = VoxelDetector(config)
    detector.eval()
    
    # Create dummy point cloud
    N = 10000
    points = torch.randn(N, 4) * 10  # Random points in range
    points[:, 3] = torch.sigmoid(points[:, 3])  # Intensity in [0, 1]
    
    with torch.no_grad():
        detections, features = detector([points])
    
    print(f"  ✓ Detection output: {len(detections)} detections")
    if features is not None and len(features) > 0:
        print(f"  ✓ Feature shape: {features[0].shape if isinstance(features, list) else features.shape}")
    else:
        print(f"  ✓ Feature shape: None")
    return True


def test_forecasting():
    """Test forecasting module"""
    print("Testing Forecasting Module...")
    config = {
        'model': {
            'forecasting': {
                'hidden_dim': 128,
                'num_layers': 3,
                'num_modes': 15,
                'prediction_horizon': 50,
                'history_horizon': 10,
                'diversity_weight': 1.0,
                'reconstruction_weight': 1.0
            }
        }
    }
    
    forecaster = DiverseForecaster(config)
    forecaster.eval()
    
    B, A, T_hist = 2, 5, 10
    agent_histories = torch.randn(B, A, T_hist, 2)
    context_features = torch.randn(B, 256)
    
    with torch.no_grad():
        predictions, probs, diversity = forecaster(
            agent_histories, context_features, mode='inference',
            planner=None, ego_state=None, goal=None, agent_sizes=None
        )
    
    print(f"  ✓ Predictions shape: {predictions.shape}")
    print(f"  ✓ Probabilities shape: {probs.shape}")
    print(f"  ✓ Diversity matrix shape: {diversity.shape if diversity is not None else 'None'}")
    
    # Check shapes
    assert predictions.shape[0] == config['model']['forecasting']['num_modes'], "Wrong number of modes"
    assert predictions.shape[1] == B, "Wrong batch size"
    assert predictions.shape[2] == A, "Wrong number of agents"
    assert predictions.shape[3] == config['model']['forecasting']['prediction_horizon'], "Wrong prediction horizon"
    
    return True


def test_scoring():
    """Test scoring module"""
    print("Testing Scoring Module...")
    config = {
        'model': {
            'scoring': {
                'hidden_dim': 64,
                'num_layers': 2
            },
            'forecasting': {
                'prediction_horizon': 50
            }
        }
    }
    
    scorer = ScenarioScorer(config)
    scorer.eval()
    
    S, B, A, T, hidden_dim = 15, 2, 5, 50, 128
    agent_encodings = torch.randn(B, A, hidden_dim)
    predicted_trajectories = torch.randn(S, B, A, T, 2)
    
    with torch.no_grad():
        scores, probabilities = scorer(agent_encodings, predicted_trajectories)
    
    print(f"  ✓ Scores shape: {scores.shape}")
    print(f"  ✓ Probabilities shape: {probabilities.shape}")
    
    # Check probabilities sum to 1
    prob_sum = probabilities.sum(dim=0)
    assert torch.allclose(prob_sum, torch.ones(B)), "Probabilities don't sum to 1"
    
    return True


def test_planning():
    """Test planning module"""
    print("Testing Planning Module...")
    config = {
        'model': {
            'planning': {
                'planning_horizon': 100,
                'shared_action_horizon': 10,
                'num_contingent_plans': 15,
                'safety_margin': 0.5,
                'comfort_weight': 0.1,
                'progress_weight': 1.0
            }
        }
    }
    
    planner = ContingencyPlanner(config)
    planner.train()  # Use train mode to allow gradients
    
    B, S, A = 2, 15, 5
    ego_state = torch.randn(B, 2)
    predictions = torch.randn(S, B, A, 50, 2)
    probabilities = torch.ones(S, B) / S
    agent_sizes = torch.ones(B, A + 1, 2) * 2.0
    goal = torch.randn(B, 2)
    
    # Don't use no_grad for planning since it needs gradients
    shared_actions, contingent_plans = planner(
        ego_state, predictions, probabilities, agent_sizes, goal
    )
    
    print(f"  ✓ Shared actions shape: {shared_actions.shape}")
    print(f"  ✓ Contingent plans shape: {contingent_plans.shape}")
    
    assert shared_actions.shape[1] == config['model']['planning']['shared_action_horizon'], "Wrong shared action horizon"
    assert contingent_plans.shape[1] == S, "Wrong number of contingent plans"
    
    return True


def test_end_to_end():
    """Test end-to-end forward pass"""
    print("Testing End-to-End Forward Pass...")
    
    config = {
        'model': {
            'detection': {
                'voxel_size': [0.2, 0.2, 0.4],
                'point_cloud_range': [-40.0, -40.0, -3.0, 40.0, 40.0, 3.0],
                'num_classes': 3,
                'backbone': 'resnet',
                'neck': 'fpn'
            },
            'forecasting': {
                'hidden_dim': 128,
                'num_layers': 3,
                'num_modes': 15,
                'prediction_horizon': 50,
                'history_horizon': 10,
                'diversity_weight': 1.0,
                'reconstruction_weight': 1.0
            },
            'scoring': {
                'hidden_dim': 64,
                'num_layers': 2
            },
            'planning': {
                'planning_horizon': 100,
                'shared_action_horizon': 10,
                'num_contingent_plans': 15,
                'safety_margin': 0.5,
                'comfort_weight': 0.1,
                'progress_weight': 1.0
            }
        }
    }
    
    model = LookOut(config)
    model.eval()
    
    B, A, T_hist = 2, 5, 10
    point_clouds = [torch.randn(10000, 4) * 10 for _ in range(B)]
    agent_histories = torch.randn(B, A, T_hist, 2)
    ego_state = torch.randn(B, 2)
    goal = torch.randn(B, 2)
    
    with torch.no_grad():
        outputs = model(
            point_clouds, agent_histories, ego_state, goal,
            mode='inference'
        )
    
    print(f"  ✓ Detections: {len(outputs['detections'])}")
    print(f"  ✓ Predictions shape: {outputs['predictions'].shape}")
    print(f"  ✓ Probabilities shape: {outputs['probabilities'].shape}")
    print(f"  ✓ Shared action shape: {outputs['shared_action'].shape}")
    print(f"  ✓ Contingent plans shape: {outputs['contingent_plans'].shape}")
    
    return True


def test_training_mode():
    """Test training mode forward pass"""
    print("Testing Training Mode...")
    
    config = {
        'model': {
            'detection': {
                'voxel_size': [0.2, 0.2, 0.4],
                'point_cloud_range': [-40.0, -40.0, -3.0, 40.0, 40.0, 3.0],
                'num_classes': 3,
                'backbone': 'resnet',
                'neck': 'fpn'
            },
            'forecasting': {
                'hidden_dim': 128,
                'num_layers': 3,
                'num_modes': 15,
                'prediction_horizon': 50,
                'history_horizon': 10,
                'diversity_weight': 1.0,
                'reconstruction_weight': 1.0
            },
            'scoring': {
                'hidden_dim': 64,
                'num_layers': 2
            },
            'planning': {
                'planning_horizon': 100,
                'shared_action_horizon': 10,
                'num_contingent_plans': 15,
                'safety_margin': 0.5,
                'comfort_weight': 0.1,
                'progress_weight': 1.0
            }
        }
    }
    
    model = LookOut(config)
    model.train()
    
    B, A, T_hist, T_fut = 2, 5, 10, 50
    point_clouds = [torch.randn(10000, 4) * 10 for _ in range(B)]
    agent_histories = torch.randn(B, A, T_hist, 2)
    agent_futures = torch.randn(B, A, T_fut, 2)
    ego_state = torch.randn(B, 2)
    goal = torch.randn(B, 2)
    
    outputs = model(
        point_clouds, agent_histories, ego_state, goal,
        mode='train', agent_futures=agent_futures
    )
    
    print(f"  ✓ Training forward pass successful")
    print(f"  ✓ Predictions shape: {outputs['predictions'].shape}")
    
    return True


def run_all_tests():
    """Run all tests"""
    print("=" * 60)
    print("Running Core Component Tests")
    print("=" * 60)
    
    tests = [
        test_detection,
        test_forecasting,
        test_scoring,
        test_planning,
        test_end_to_end,
        test_training_mode
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append((test.__name__, result))
            print()
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results.append((test.__name__, False))
            print()
    
    print("=" * 60)
    print("Test Results:")
    print("=" * 60)
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(r[1] for r in results)
    print("=" * 60)
    if all_passed:
        print("All tests passed!")
    else:
        print("Some tests failed!")
    print("=" * 60)
    
    return all_passed


if __name__ == '__main__':
    run_all_tests()

