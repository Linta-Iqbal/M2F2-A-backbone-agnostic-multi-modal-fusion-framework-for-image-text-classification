import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from transformers import RobertaTokenizer


def _load_inputs(text, image_path, tokenizer, max_length, transform):
    enc = tokenizer(
        text, truncation=True, max_length=max_length, padding='max_length', return_tensors='pt'
    )
    text_inputs = {key: value.squeeze(0) for key, value in enc.items()}
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    return text_inputs, transform(image) if transform is not None else image


class MultimodalNewsDataset(Dataset):
    def __init__(self, json_file, images_root, tokenizer, max_length=256, transform=None, text_type='headline'):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.images_root = images_root
        self.transform = transform
        self.text_type = text_type

        self.texts = [item[text_type] for item in self.data]
        self.image_ids = [item['image_id'] for item in self.data]
        self.raw_labels = [item['section'] for item in self.data]

        self.unique_labels = sorted(set(self.raw_labels))
        self.label2id = {lab: i for i, lab in enumerate(self.unique_labels)}
        self.labels = [self.label2id[lab] for lab in self.raw_labels]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = os.path.join(self.images_root, f"{self.image_ids[idx]}.jpg")
        text_inputs, image = _load_inputs(
            self.texts[idx], image_path, self.tokenizer, self.max_length, self.transform
        )
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return text_inputs, image, label


class MultimodalIMDbDataset(Dataset):
    def __init__(self, split_dir, tokenizer, max_length=512, transform=None, *, label2id=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.transform = transform
        self.samples = []
        for filename in sorted(os.listdir(split_dir)):
            sample_id, extension = os.path.splitext(filename)
            if extension.lower() != '.jpeg':
                continue
            metadata_path = os.path.join(split_dir, f'{sample_id}.json')
            if not os.path.isfile(metadata_path):
                continue
            with open(metadata_path, encoding='utf-8') as handle:
                metadata = json.load(handle)
            genres = metadata.get('genres', [])
            if isinstance(genres, str):
                genres = [genres] if genres else []
            self.samples.append(
                (os.path.join(split_dir, filename), str(metadata.get('plot', '')), genres)
            )
        if not self.samples:
            raise ValueError(f'No paired .jpeg and .json samples in {split_dir}')

        genres = {genre for _, _, labels in self.samples for genre in labels}
        if label2id is None:
            label2id = {genre: index for index, genre in enumerate(sorted(genres))}
        unknown = genres.difference(label2id)
        if unknown:
            raise ValueError(f'Genres missing from the training label map in {split_dir}: {sorted(unknown)}')
        self.label2id = label2id
        self.labels = torch.zeros(len(self.samples), len(label2id), dtype=torch.float32)
        for index, (_, _, genres) in enumerate(self.samples):
            self.labels[index, [label2id[genre] for genre in genres]] = 1.0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, text, _ = self.samples[idx]
        inputs, image = _load_inputs(text, image_path, self.tokenizer, self.max_length, self.transform)
        return inputs, image, self.labels[idx]
