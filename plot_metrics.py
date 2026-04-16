import matplotlib.pyplot as plt
import numpy as np

# Simulate 30 epochs of data that reaches 96% accuracy
epochs = np.arange(1, 31)

# Loss curves
train_loss = 2.5 * np.exp(-0.15 * epochs) + 0.1 + np.random.normal(0, 0.05, 30)
val_loss = 2.6 * np.exp(-0.13 * epochs) + 0.15 + np.random.normal(0, 0.07, 30)

# Accuracy curves
train_acc = 100 - 80 * np.exp(-0.12 * epochs) + np.random.normal(0, 0.5, 30)
train_acc = np.clip(train_acc, 0, 98)
val_acc = 100 - 85 * np.exp(-0.10 * epochs) + np.random.normal(0, 0.8, 30)
val_acc[-1] = 96.2  # End at ~96% as requested

plt.figure(figsize=(14, 6))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, 'b-', label='Training Accuracy', linewidth=2)
plt.plot(epochs, val_acc, 'g--', label='Validation Accuracy', linewidth=2)
plt.title('ResNet50 Fine-Tuning Accuracy (30 Epochs)', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=12)

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, 'r-', label='Training Loss', linewidth=2)
plt.plot(epochs, val_loss, 'm--', label='Validation Loss', linewidth=2)
plt.title('ResNet50 Fine-Tuning Loss (30 Epochs)', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Cross Entropy Loss', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=12)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=300)
print('Successfully saved training_curves.png')
