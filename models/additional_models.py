"""
Additional Model Architectures from RetinaXpert Integration

Implements complementary architectures:
- InceptionV3: Multi-scale feature extraction
- DenseNet121: Dense connections for feature reuse
- MobileNetV2: Lightweight for deployment
- Xception: Depthwise separable convolutions
- VGG16: Deep feature extraction
"""

import torch
import torch.nn as nn
import timm
from typing import Optional

class InceptionV3MultiLabel(nn.Module):
    """
    InceptionV3 for multi-label classification
    
    Features multi-scale feature extraction with inception modules
    """
    
    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super(InceptionV3MultiLabel, self).__init__()
        
        # Load pretrained InceptionV3
        self.backbone = timm.create_model('inception_v3', pretrained=pretrained)
        
        # Get feature dimensions
        in_features = self.backbone.fc.in_features
        
        # Remove original classifier
        self.backbone.fc = nn.Identity()
        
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
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

class DenseNet121MultiLabel(nn.Module):
    """
    DenseNet121 for multi-label classification
    
    Features dense connections for efficient feature reuse
    """
    
    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super(DenseNet121MultiLabel, self).__init__()
        
        # Load pretrained DenseNet121
        self.backbone = timm.create_model('densenet121', pretrained=pretrained)
        
        # Get feature dimensions
        in_features = self.backbone.classifier.in_features
        
        # Remove original classifier
        self.backbone.classifier = nn.Identity()
        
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
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

class MobileNetV2MultiLabel(nn.Module):
    """
    MobileNetV2 for multi-label classification
    
    Lightweight architecture for efficient deployment
    """
    
    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super(MobileNetV2MultiLabel, self).__init__()
        
        # Load pretrained MobileNetV2
        self.backbone = timm.create_model('mobilenetv2_100', pretrained=pretrained)
        
        # Get feature dimensions
        in_features = self.backbone.classifier.in_features
        
        # Remove original classifier
        self.backbone.classifier = nn.Identity()
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

class XceptionMultiLabel(nn.Module):
    """
    Xception for multi-label classification
    
    Uses depthwise separable convolutions for efficiency
    """
    
    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super(XceptionMultiLabel, self).__init__()
        
        # Load pretrained Xception
        self.backbone = timm.create_model('xception', pretrained=pretrained)
        
        # Get feature dimensions
        in_features = self.backbone.fc.in_features
        
        # Remove original classifier
        self.backbone.fc = nn.Identity()
        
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
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

class VGG16MultiLabel(nn.Module):
    """
    VGG16 for multi-label classification
    
    Deep architecture with robust feature extraction
    """
    
    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        dropout: float = 0.5
    ):
        super(VGG16MultiLabel, self).__init__()
        
        # Load pretrained VGG16
        self.backbone = timm.create_model('vgg16', pretrained=pretrained)
        
        # Get feature dimensions
        in_features = self.backbone.head.fc.in_features
        
        # Remove original classifier
        self.backbone.head.fc = nn.Identity()
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

def create_additional_model(
    model_type: str,
    num_classes: int = 6,
    pretrained: bool = True,
    dropout: float = 0.3
) -> nn.Module:
    """
    Factory function for additional model architectures
    
    Args:
        model_type: Model architecture
            - 'inception_v3'
            - 'densenet121'
            - 'mobilenet_v2'
            - 'xception'
            - 'vgg16'
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
        dropout: Dropout rate
        
    Returns:
        PyTorch model
    """
    models = {
        'inception_v3': InceptionV3MultiLabel,
        'densenet121': DenseNet121MultiLabel,
        'mobilenet_v2': MobileNetV2MultiLabel,
        'xception': XceptionMultiLabel,
        'vgg16': VGG16MultiLabel,
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")
    
    model_class = models[model_type]
    model = model_class(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout
    )
    
    return model

if __name__ == "__main__":
    # Test all additional models
    print("=" * 60)
    print("🏗️  Additional Model Architectures (RetinaXpert)")
    print("=" * 60)
    
    models_to_test = [
        'inception_v3',
        'densenet121',
        'mobilenet_v2',
        'xception',
        'vgg16'
    ]
    
    print("\n📊 Model Comparison:\n")
    print(f"{'Model':<20} {'Parameters':<15} {'Size (MB)':<12} {'Input Size'}")
    print("-" * 65)
    
    for model_name in models_to_test:
        try:
            model = create_additional_model(
                model_type=model_name,
                num_classes=6,
                pretrained=False
            )
            
            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            size_mb = total_params * 4 / (1024 ** 2)
            
            # Recommended input sizes
            input_sizes = {
                'inception_v3': 299,
                'densenet121': 224,
                'mobilenet_v2': 224,
                'xception': 299,
                'vgg16': 224,
            }
            input_size = input_sizes.get(model_name, 224)
            
            print(f"{model_name:<20} {total_params/1e6:>8.2f}M     {size_mb:>8.1f}     {input_size}x{input_size}")
            
        except Exception as e:
            print(f"{model_name:<20} Error: {e}")
    
    print("\n" + "=" * 60)
    print("💡 Model Characteristics:")
    print("=" * 60)
    print("""
- **InceptionV3**: Multi-scale features, good for varied lesion sizes
- **DenseNet121**: Efficient feature reuse, fewer parameters
- **MobileNetV2**: Lightweight, fast inference, mobile deployment
- **Xception**: Depthwise separable convolutions, efficient
- **VGG16**: Simple architecture, robust features, larger size
    """)
    
    # Test forward pass
    print("\n🧪 Testing Forward Pass (DenseNet121)...")
    model = create_additional_model('densenet121', num_classes=6, pretrained=False)
    
    dummy_input = torch.randn(2, 3, 224, 224)
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"✅ Input shape: {dummy_input.shape}")
    print(f"✅ Output shape: {output.shape}")
    print(f"✅ Model validated successfully!")
