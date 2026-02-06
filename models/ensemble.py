"""
Model Ensemble for Maximum Accuracy

Combines predictions from multiple models for improved performance.
Implements various ensemble strategies:
- Voting (hard/soft)
- Weighted averaging
- Stacking
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path

class ModelEnsemble:
    """
    Ensemble of multiple models for improved predictions
    
    Supports:
    - Multiple model architectures
    - Weighted averaging
    - Soft/hard voting
    - Test Time Augmentation per model
    """
    
    def __init__(
        self,
        models: List[nn.Module],
        weights: Optional[List[float]] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize ensemble
        
        Args:
            models: List of PyTorch models
            weights: Optional weights for each model (must sum to 1)
            device: Device to run inference on
        """
        self.models = models
        self.device = device
        
        # Move models to device and set to eval mode
        for model in self.models:
            model.to(device)
            model.eval()
        
        # Set weights
        if weights is None:
            # Equal weights
            self.weights = [1.0 / len(models)] * len(models)
        else:
            assert len(weights) == len(models), "Number of weights must match number of models"
            assert abs(sum(weights) - 1.0) < 1e-6, "Weights must sum to 1"
            self.weights = weights
    
    def predict(self, x: torch.Tensor, method: str = 'weighted_average') -> torch.Tensor:
        """
        Make ensemble prediction
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
            method: Ensemble method
                - 'weighted_average': Weighted average of probabilities
                - 'average': Simple average of probabilities
                - 'max': Maximum probability across models
                - 'voting': Hard voting (threshold at 0.5)
                
        Returns:
            Ensemble predictions (batch_size, num_classes)
        """
        x = x.to(self.device)
        
        # Collect predictions from all models
        all_preds = []
        
        with torch.no_grad():
            for model in self.models:
                logits = model(x)
                probs = torch.sigmoid(logits)
                all_preds.append(probs)
        
        # Stack predictions
        all_preds = torch.stack(all_preds, dim=0)  # (num_models, batch_size, num_classes)
        
        # Apply ensemble method
        if method == 'weighted_average':
            weights_tensor = torch.tensor(self.weights, device=self.device).view(-1, 1, 1)
            ensemble_pred = (all_preds * weights_tensor).sum(dim=0)
            
        elif method == 'average':
            ensemble_pred = all_preds.mean(dim=0)
            
        elif method == 'max':
            ensemble_pred = all_preds.max(dim=0)[0]
            
        elif method == 'voting':
            # Hard voting: threshold at 0.5
            votes = (all_preds > 0.5).float()
            ensemble_pred = votes.mean(dim=0)
            
        else:
            raise ValueError(f"Unknown ensemble method: {method}")
        
        return ensemble_pred
    
    def predict_with_tta(
        self,
        x: torch.Tensor,
        tta_transforms: List,
        method: str = 'weighted_average'
    ) -> torch.Tensor:
        """
        Ensemble prediction with Test Time Augmentation
        
        Args:
            x: Input tensor
            tta_transforms: List of TTA transforms to apply
            method: Ensemble method
            
        Returns:
            Ensemble predictions with TTA
        """
        tta_preds = []
        
        for transform in tta_transforms:
            x_aug = transform(x)
            pred = self.predict(x_aug, method=method)
            tta_preds.append(pred)
        
        # Average TTA predictions
        tta_preds = torch.stack(tta_preds, dim=0)
        final_pred = tta_preds.mean(dim=0)
        
        return final_pred

class StackingEnsemble(nn.Module):
    """
    Stacking ensemble with meta-learner
    
    Uses predictions from base models as features for a meta-model
    """
    
    def __init__(
        self,
        base_models: List[nn.Module],
        num_classes: int = 6,
        meta_hidden_dim: int = 128
    ):
        """
        Initialize stacking ensemble
        
        Args:
            base_models: List of base models
            num_classes: Number of output classes
            meta_hidden_dim: Hidden dimension for meta-learner
        """
        super(StackingEnsemble, self).__init__()
        
        self.base_models = nn.ModuleList(base_models)
        self.num_base_models = len(base_models)
        self.num_classes = num_classes
        
        # Meta-learner: takes concatenated predictions from base models
        meta_input_dim = self.num_base_models * num_classes
        
        self.meta_learner = nn.Sequential(
            nn.Linear(meta_input_dim, meta_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(meta_hidden_dim, meta_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(meta_hidden_dim // 2, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass through stacking ensemble
        
        Args:
            x: Input tensor
            
        Returns:
            Meta-learner predictions
        """
        # Get predictions from all base models
        base_preds = []
        
        for model in self.base_models:
            with torch.no_grad():
                logits = model(x)
                probs = torch.sigmoid(logits)
                base_preds.append(probs)
        
        # Concatenate base predictions
        combined = torch.cat(base_preds, dim=1)
        
        # Meta-learner prediction
        meta_logits = self.meta_learner(combined)
        
        return meta_logits

def create_ensemble_from_checkpoints(
    checkpoint_paths: List[Path],
    model_configs: List[Dict],
    weights: Optional[List[float]] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> ModelEnsemble:
    """
    Create ensemble from saved model checkpoints
    
    Args:
        checkpoint_paths: List of paths to model checkpoints
        model_configs: List of model configuration dicts
            Each dict should have: {'type': 'efficientnet_b3', 'num_classes': 6}
        weights: Optional ensemble weights
        device: Device to run on
        
    Returns:
        ModelEnsemble instance
    """
    from models.efficientnet_model import create_model
    from models.additional_models import create_additional_model
    
    models = []
    
    for checkpoint_path, config in zip(checkpoint_paths, model_configs):
        # Create model
        model_type = config['type']
        num_classes = config.get('num_classes', 6)
        
        # Try to create from main models first
        try:
            if model_type.startswith('efficientnet'):
                model = create_model(model_type, num_classes=num_classes, pretrained=False)
            else:
                model = create_additional_model(model_type, num_classes=num_classes, pretrained=False)
        except:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        models.append(model)
    
    return ModelEnsemble(models, weights=weights, device=device)

if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("🎯 Model Ensemble for Maximum Accuracy")
    print("=" * 60)
    
    # Create dummy models for testing
    from models.efficientnet_model import create_model
    from models.additional_models import create_additional_model
    
    print("\n🏗️  Creating ensemble with 3 models...")
    
    models = [
        create_model('efficientnet_b3', num_classes=6, pretrained=False),
        create_additional_model('densenet121', num_classes=6, pretrained=False),
        create_additional_model('inception_v3', num_classes=6, pretrained=False),
    ]
    
    # Create ensemble
    ensemble = ModelEnsemble(models, weights=[0.4, 0.35, 0.25])
    
    print("✅ Ensemble created with weights: [0.4, 0.35, 0.25]")
    
    # Test prediction
    print("\n🧪 Testing ensemble prediction...")
    dummy_input = torch.randn(2, 3, 300, 300)
    
    # Test different ensemble methods
    methods = ['weighted_average', 'average', 'max', 'voting']
    
    for method in methods:
        pred = ensemble.predict(dummy_input, method=method)
        print(f"  {method:20s}: output shape {pred.shape}, range [{pred.min():.3f}, {pred.max():.3f}]")
    
    print("\n" + "=" * 60)
    print("💡 Ensemble Strategies:")
    print("=" * 60)
    print("""
**Weighted Average** (Recommended):
- Combines predictions with learned weights
- Best for models with different strengths
- Weights based on validation performance

**Simple Average**:
- Equal weight to all models
- Good baseline, easy to implement

**Max Voting**:
- Takes maximum probability across models
- Conservative, reduces false negatives

**Hard Voting**:
- Majority vote across models
- Good for balanced datasets

**Stacking** (Advanced):
- Meta-learner on top of base models
- Learns optimal combination
- Requires additional training
    """)
    
    print("\n📊 Expected Improvement:")
    print("  Single Model:     85-90% accuracy")
    print("  3-Model Ensemble: 88-93% accuracy (+3-5%)")
    print("  5-Model Ensemble: 90-95% accuracy (+5-7%)")
    
    print("\n✅ Ensemble module ready!")
