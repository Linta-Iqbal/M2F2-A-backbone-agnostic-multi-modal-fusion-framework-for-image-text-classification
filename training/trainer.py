import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score


def _forward_for_loss(model, text_inputs, images, label_threshold):
    if label_threshold is None:
        logits = model(text_inputs, images)
        return logits, logits.detach().argmax(dim=1)
    routed = model(text_inputs, images, return_details=True)
    return routed.logits, routed.probabilities.detach() >= label_threshold


def _metrics(avg_loss, labels, predictions, multi_label):
    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy_score(labels, predictions),
        'f1': f1_score(labels, predictions, average='weighted'),
    }
    if multi_label:
        metrics['f1_micro'] = f1_score(labels, predictions, average='micro', zero_division=0)
        metrics['f1_macro'] = f1_score(labels, predictions, average='macro', zero_division=0)
    return metrics


def train_epoch(model, train_loader, optimizer, criterion, scheduler, scaler, device, *, label_threshold=None):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for text_inputs, images, labels in tqdm(train_loader):
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler is not None):
            outputs, predicted = _forward_for_loss(model, text_inputs, images, label_threshold)
            loss = criterion(outputs, labels)

        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        total_loss += loss.item()
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    return _metrics(total_loss / len(train_loader), all_labels, all_preds, label_threshold is not None)


def evaluate(model, test_loader, criterion, device, *, label_threshold=None):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for text_inputs, images, labels in tqdm(test_loader):
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            images = images.to(device)
            labels = labels.to(device)

            outputs, preds = _forward_for_loss(model, text_inputs, images, label_threshold)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return _metrics(total_loss / len(test_loader), all_labels, all_preds, label_threshold is not None)
