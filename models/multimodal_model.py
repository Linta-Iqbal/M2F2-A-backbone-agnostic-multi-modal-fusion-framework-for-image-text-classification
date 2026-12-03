import torch.nn as nn
import timm
from transformers import RobertaModel
from .mamba_module import DualModalityMamba
from .attention_module import AttentionModule
from .classification import MultiClassificationHead
from .post_layer import FeaturePooling

class MultimodalModel(nn.Module):
    def __init__(self, text_model, image_model, num_labels, config):
        super().__init__()
        self.text_model = text_model
        self.image_model = image_model
        self.num_labels = num_labels
        self.config = config

        self.aligner = DualModalityMamba(config)
        self.attention = AttentionModule(config)
        self.pool = FeaturePooling()
        self.multiclassification = MultiClassificationHead(num_labels, config)

    def forward(self, text_inputs, images, *, return_details=False):
        text_outputs = self.text_model(**text_inputs)
        text_features = text_outputs.last_hidden_state[:, :, :]

        image_features = self.image_model.forward_features(images)

        text_features_aligned, image_features_aligned = self.aligner(text_features, image_features)
        text_mask = text_inputs.get('attention_mask')
        text_padding_mask = ~text_mask.bool() if text_mask is not None else None
        image_attended, text_attended = self.attention(
            text_features_aligned, image_features_aligned, text_padding_mask=text_padding_mask
        )
        text_pooled = self.pool(
            text_attended, has_cls=self.config.TEXT_HAS_CLS, token_mask=text_mask
        )
        image_pooled = self.pool(image_attended, has_cls=self.config.IMAGE_HAS_CLS)
        output = self.multiclassification(
            text_pooled, image_pooled, return_details=return_details
        )

        return output
