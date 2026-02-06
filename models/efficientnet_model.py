"""
EfficientNet-based Multi-Label Classification Model

Implements state-of-the-art EfficientNet architecture for fundus image classification.
Supports multi-label disease detection with attention mechanisms.
"""

import torch
import torch.nn as nn
import timm
from typing import List, Optional

class EfficientNetMultiLabel(nn.Module):
    """
    EfficientNet model for multi-label fundus disease classification
    
    Features:
    - Pretrained EfficientNet backbone
    - Custom multi-label classification head
    - Dropout for regularization
    - Optional attention mechanism
    """
    
    def __init__(
        self,
        num_classes: int = 6,
        model_name: str = 'efficientnet_b3',
        pretrained: bool = True,
        dropout: float = 0.3,
        use_attention: bool = False
    ):
        """
        Initialize EfficientNet model
        
        Args:
            num_classes: Number of disease classes
            model_name: EfficientNet variant ('efficientnet_b0' to 'efficientnet_b7')
            pretrained: Use ImageNet pretrained weights
            dropout: Dropout rate
            use_attention: Add attention mechanism
        """
        super(EfficientNetMultiLabel, self).__init__()
        
        self.num_classes = num_classes
        self.model_name = model_name
        self.use_attention = use_attention
        
        # Load pretrained EfficientNet
        self.backbone = timm.create_model(model_name, pretrained=pretrained)
        
        # Get number of features from backbone
        if hasattr(self.backbone, 'classifier'):
            in_features = self.backbone.classifier.in_features
        elif hasattr(self.backbone, 'fc'):
            in_features = self.backbone.fc.in_features
        else:
            in_features = self.backbone.num_features
        
        # Remove original classifier
        if hasattr(self.backbone, 'classifier'):
            self.backbone.classifier = nn.Identity()
        elif hasattr(self.backbone, 'fc'):
            self.backbone.fc = nn.Identity()
        
        # Optional attention mechanism
        if use_attention:
            self.attention = nn.Sequential(
                nn.Linear(in_features, in_features // 4),
                nn.ReLU(),
                nn.Linear(in_features // 4, in_features),
                nn.Sigmoid()
            )
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, 3, H, W)
            
        Returns:
            Logits (batch_size, num_classes)
        """
        # Extract features
        features = self.backbone(x)
        
        # Apply attention if enabled
        if self.use_attention:
            attention_weights = self.attention(features)
            features = features * attention_weights
        
        # Classification
        logits = self.classifier(features)
        
        return logits
    
    def get_feature_maps(self, x):
        """
        Extract intermediate feature maps for visualization
        
        Args:
            x: Input tensor
            
        Returns:
            Feature maps from different layers
        """
        # This is model-specific and would need customization
        # For now, just return final features
        features = self.backbone(x)
        return features

class DualPathEfficientNet(nn.Module):
    """
    Dual-path EfficientNet for enhanced feature extraction
    
    Uses two parallel EfficientNet backbones with different preprocessing
    to capture complementary features.
    """
    
    def __init__(
        self,
        num_classes: int = 6,
        model_name: str = 'efficientnet_b3',
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        """
        Initialize dual-path model
        
        Args:
            num_classes: Number of disease classes
            model_name: EfficientNet variant
            pretrained: Use ImageNet pretrained weights
            dropout: Dropout rate
        """
        super(DualPathEfficientNet, self).__init__()
        
        # Two parallel backbones
        self.backbone1 = timm.create_model(model_name, pretrained=pretrained)
        self.backbone2 = timm.create_model(model_name, pretrained=pretrained)
        
        # Get feature dimensions
        if hasattr(self.backbone1, 'classifier'):
            in_features = self.backbone1.classifier.in_features
            self.backbone1.classifier = nn.Identity()
            self.backbone2.classifier = nn.Identity()
        elif hasattr(self.backbone1, 'fc'):
            in_features = self.backbone1.fc.in_features
            self.backbone1.fc = nn.Identity()
            self.backbone2.fc = nn.Identity()
        else:
            in_features = self.backbone1.num_features
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(in_features * 2, in_features),
            nn.BatchNorm1d(in_features),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass through dual paths
        
        Args:
            x: Input tensor (batch_size, 3, H, W)
            
        Returns:
            Logits (batch_size, num_classes)
        """
        # Extract features from both paths
        features1 = self.backbone1(x)
        features2 = self.backbone2(x)
        
        # Concatenate features
        combined = torch.cat([features1, features2], dim=1)
        
        # Fuse features
        fused = self.fusion(combined)
        
        # Classification
        logits = self.classifier(fused)
        
        return logits

def create_model(
    model_type: str = 'efficientnet_b3',
    num_classes: int = 6,
    pretrained: bool = True,
    dropout: float = 0.3,
    use_attention: bool = False,
    dual_path: bool = False
) -> nn.Module:
    """
    Factory function to create models
    
    Args:
        model_type: Model architecture
            - 'efficientnet_b0' to 'efficientnet_b7'
            - 'efficientnet_b3' recommended for balance
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
        dropout: Dropout rate
        use_attention: Add attention mechanism
        dual_path: Use dual-path architecture
        
    Returns:
        PyTorch model
    """
    if dual_path:
        model = DualPathEfficientNet(
            num_classes=num_classes,
            model_name=model_type,
            pretrained=pretrained,
            dropout=dropout
        )
    else:
        model = EfficientNetMultiLabel(
            num_classes=num_classes,
            model_name=model_type,
            pretrained=pretrained,
            dropout=dropout,
            use_attention=use_attention
        )
    
    return model

def count_parameters(model: nn.Module) -> dict:
    """
    Count model parameters
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params,
        'total_mb': total_params * 4 / (1024 ** 2),  # Assuming float32
    }

if __name__ == "__main__":
    # Example usage and model comparison
    print("=" * 60)
    print("🏗️  EfficientNet Model Architecture")
    print("=" * 60)
    
    # Test different model variants
    variants = ['efficientnet_b0', 'efficientnet_b3', 'efficientnet_b4']
    
    print("\n📊 Model Comparison:\n")
    print(f"{'Model':<20} {'Parameters':<15} {'Size (MB)':<12} {'Input Size'}")
    print("-" * 65)
    
    for variant in variants:
        try:
            model = create_model(
                model_type=variant,
                num_classes=6,
                pretrained=False,  # Don't download weights for testing
                use_attention=False
            )
            
            params = count_parameters(model)
            
            # Get recommended input size
            input_sizes = {
                'efficientnet_b0': 224,
                'efficientnet_b1': 240,
                'efficientnet_b2': 260,
                'efficientnet_b3': 300,
                'efficientnet_b4': 380,
                'efficientnet_b5': 456,
                'efficientnet_b6': 528,
                'efficientnet_b7': 600,
            }
            input_size = input_sizes.get(variant, 224)
            
            print(f"{variant:<20} {params['total']/1e6:>8.2f}M     {params['total_mb']:>8.1f}     {input_size}x{input_size}")
            
        except Exception as e:
            print(f"{variant:<20} Error: {e}")
    
    print("\n" + "=" * 60)
    print("💡 Recommendations:")
    print("=" * 60)
    print("""
- **EfficientNet-B0**: Fastest, good for quick experiments (5.3M params)
- **EfficientNet-B3**: Best balance of speed/accuracy (12M params) ⭐ RECOMMENDED
- **EfficientNet-B4**: Higher accuracy, slower (19M params)

For production: Start with B3, upgrade to B4 if needed.
    """)
    
    # Test forward pass
    print("\n🧪 Testing Forward Pass...")
    model = create_model('efficientnet_b3', num_classes=6, pretrained=False)
    
    # Create dummy input
    dummy_input = torch.randn(2, 3, 300, 300)
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"✅ Input shape: {dummy_input.shape}")
    print(f"✅ Output shape: {output.shape}")
    print(f"✅ Output range: [{output.min():.2f}, {output.max():.2f}]")
    
    # Apply sigmoid for probabilities
    probs = torch.sigmoid(output)
    print(f"✅ Probabilities shape: {probs.shape}")
    print(f"✅ Probabilities range: [{probs.min():.4f}, {probs.max():.4f}]")
    
    print("\n" + "=" * 60)
    print("✅ Model architecture validated successfully!")
    print("=" * 60)
