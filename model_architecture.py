"""
Model Architecture for Arabic EOU Detection

This module defines the neural network architecture for End-of-Utterance detection
using CAMeLBERT as the base encoder.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig


class ArabicEOUModel(nn.Module):
    """
    Arabic End-of-Utterance Detection Model
    
    Architecture:
        - Base: CAMeLBERT encoder
        - Classification head: Binary EOU prediction
        - Input: Arabic text (last N tokens)
        - Output: Probability of EOU [0, 1]
    """
    
    def __init__(
        self,
        model_name: str = "CAMeL-Lab/bert-base-arabic-camelbert-msa",
        hidden_size: int = 256,
        dropout: float = 0.1,
        freeze_encoder: bool = False
    ):
        """
        Initialize the EOU detection model.
        
        Args:
            model_name: Hugging Face model identifier
            hidden_size: Size of intermediate hidden layer
            dropout: Dropout probability
            freeze_encoder: Whether to freeze the encoder weights
        """
        super(ArabicEOUModel, self).__init__()
        
        # Load pre-trained Arabic BERT
        self.encoder = AutoModel.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)
        
        # Freeze encoder if specified (for faster training)
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        # Get encoder output dimension
        encoder_dim = self.config.hidden_size  # 768 for BERT-base
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(encoder_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )
        
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            token_type_ids: Token type IDs [batch_size, seq_len]
            
        Returns:
            eou_prob: EOU probability [batch_size, 1]
        """
        # Get encoder outputs
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
        
        # Classification
        eou_prob = self.classifier(cls_output)  # [batch_size, 1]
        
        return eou_prob
    
    def predict(self, input_ids, attention_mask=None, threshold=0.5):
        """
        Make binary predictions.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            threshold: Classification threshold
            
        Returns:
            predictions: Binary predictions (0 or 1)
            probabilities: EOU probabilities
        """
        self.eval()
        with torch.no_grad():
            probabilities = self.forward(input_ids, attention_mask)
            predictions = (probabilities > threshold).long()
        
        return predictions, probabilities


class ArabicEOUTokenizer:
    """Wrapper for Arabic tokenizer with EOU-specific preprocessing."""
    
    def __init__(self, model_name: str = "CAMeL-Lab/bert-base-arabic-camelbert-msa"):
        """Initialize tokenizer."""
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
    def __call__(self, texts, max_length=128, padding=True, truncation=True):
        """
        Tokenize texts.
        
        Args:
            texts: List of Arabic texts or single text
            max_length: Maximum sequence length
            padding: Whether to pad sequences
            truncation: Whether to truncate sequences
            
        Returns:
            Tokenized inputs (dict with input_ids, attention_mask, etc.)
        """
        return self.tokenizer(
            texts,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors="pt"
        )
    
    def decode(self, token_ids):
        """Decode token IDs back to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


def load_model(checkpoint_path: str, device: str = "cpu"):
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on
        
    Returns:
        model: Loaded model
        tokenizer: Tokenizer
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize model with saved config
    model = ArabicEOUModel(
        model_name=checkpoint.get('model_name', 'CAMeL-Lab/bert-base-arabic-camelbert-msa'),
        hidden_size=checkpoint.get('hidden_size', 256),
        dropout=checkpoint.get('dropout', 0.1)
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Load tokenizer
    tokenizer = ArabicEOUTokenizer(
        model_name=checkpoint.get('model_name', 'CAMeL-Lab/bert-base-arabic-camelbert-msa')
    )
    
    return model, tokenizer


def save_model(model, tokenizer, save_path: str, **kwargs):
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        tokenizer: Tokenizer
        save_path: Path to save checkpoint
        **kwargs: Additional metadata to save
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_name': kwargs.get('model_name', 'CAMeL-Lab/bert-base-arabic-camelbert-msa'),
        'hidden_size': kwargs.get('hidden_size', 256),
        'dropout': kwargs.get('dropout', 0.1),
        **kwargs
    }
    
    torch.save(checkpoint, save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    # Test model initialization
    print("Testing Arabic EOU Model...")
    
    model = ArabicEOUModel()
    tokenizer = ArabicEOUTokenizer()
    
    # Test input
    test_text = "السلام عليكم ورحمة الله"
    inputs = tokenizer([test_text])
    
    # Forward pass
    output = model(inputs['input_ids'], inputs['attention_mask'])
    
    print(f"Input: {test_text}")
    print(f"Output shape: {output.shape}")
    print(f"EOU Probability: {output.item():.4f}")
    print("\nModel architecture:")
    print(model)
