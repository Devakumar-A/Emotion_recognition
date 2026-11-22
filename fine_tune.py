import torch
import torch.nn as nn
import torch.optim as optim
import copy

def fine_tune_patient_model(base_model, patient_data_tensor, patient_labels_tensor):
    """
    Performs Few-Shot Transfer Learning to calibrate the model to a specific patient.
    
    Args:
        base_model (nn.Module): The pre-trained ResNet-MLP model.
        patient_data_tensor (Tensor): New calibration data (e.g., shape [30, 105]).
        patient_labels_tensor (Tensor): Labels for the data (e.g., 0=Neutral, 1=Fear).
        
    Returns:
        finetuned_model (nn.Module): The personalized model.
    """
    print("--- Starting Patient Calibration ---")
    
    # 1. Create a deep copy to avoid messing up the original global model
    finetuned_model = copy.deepcopy(base_model)
    
    # 2. FREEZE Feature Extractor Layers (The "General Brain Knowledge")
    # We loop through parameters. Assuming 'classifier' is the name of the last layer.
    for name, param in finetuned_model.named_parameters():
        if "classifier" not in name: 
            param.requires_grad = False  # Lock these weights
        else:
            param.requires_grad = True   # Unlock classifier for retraining
            
    # 3. Setup Optimizer for ONLY the classifier
    # Using a lower learning rate for stability
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, finetuned_model.parameters()), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # 4. Training Loop (Few-Shot Learning)
    finetuned_model.train()
    epochs = 5  # Quick calibration
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Forward pass
        outputs = finetuned_model(patient_data_tensor)
        loss = criterion(outputs, patient_labels_tensor)
        
        # Backward pass (updates only the classifier)
        loss.backward()
        optimizer.step()
        
    print(f"--- Calibration Complete. Final Loss: {loss.item():.4f} ---")
    
    # Switch back to eval mode for prediction
    finetuned_model.eval()
    return finetuned_model