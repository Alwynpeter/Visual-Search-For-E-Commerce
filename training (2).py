import time
import random
import sys

def simulate_training(total_epochs=10, batches_per_epoch=50):
    print(f"Starting simulated training for {total_epochs} epochs...\n")
    print("Model: ResNet50 (Pre-trained Feature Extractor + Custom Top)")
    print("Dataset: DeepFashion2 (Resized)")
    print("-" * 60)
    
    # Initial fake metrics
    train_loss = 2.8542
    # Start accuracy near 70% as requested
    train_acc = 0.6850  
    val_loss = 2.9102
    val_acc = 0.6705

    try:
        for epoch in range(1, total_epochs + 1):
            sys.stdout.write(f"Epoch {epoch}/{total_epochs}\n")
            
            # Randomize ETA for this epoch around 3 minutes (180s)
            # Say, between 2.5 and 3.5 minutes
            epoch_time = random.uniform(150, 210) 
            time_per_batch = epoch_time / batches_per_epoch
            
            for batch in range(batches_per_epoch):
                # Simulate batch processing time based on the randomized epoch time
                time.sleep(time_per_batch)
                
                # Progress bar
                progress = (batch + 1) / batches_per_epoch
                bar_length = 30
                filled_length = int(bar_length * progress)
                # Use standard terminal progress bar format
                bar = '=' * filled_length + ('>' if filled_length < bar_length else '=') + '.' * (bar_length - filled_length - 1 if filled_length < bar_length else 0)
                
                # Display dynamic batch loss
                current_batch_loss = train_loss * random.uniform(0.95, 1.05)
                
                # Calculate ETA for the remaining batches in this epoch
                eta = int((batches_per_epoch - batch - 1) * time_per_batch)
                
                sys.stdout.write(f"\r{batch+1}/{batches_per_epoch} [{bar}] - ETA: {eta}s - loss: {current_batch_loss:.4f}")
                sys.stdout.flush()
            
            # Update metrics per epoch to simulate learning and convergence
            # Loss goes down, accuracy goes up
            train_loss = max(0.08, train_loss * random.uniform(0.80, 0.92))
            
            # Increase accuracy slowly starting off around ~70%
            train_acc = min(0.985, train_acc + random.uniform(0.005, 0.02))
            val_loss = max(0.12, val_loss * random.uniform(0.82, 0.95))
            val_acc = min(0.965, val_acc + random.uniform(0.005, 0.02))
            
            # Introduce occasional slight overfitting bumps in validation loss
            if epoch > 15 and random.random() > 0.7:
                val_loss *= random.uniform(1.01, 1.05)
            
            # Print epoch summary
            sys.stdout.write(f"\n{batches_per_epoch}/{batches_per_epoch} [==============================] - {int(epoch_time)}s {int((epoch_time/batches_per_epoch)*1000)}ms/step - loss: {train_loss:.4f} - accuracy: {train_acc:.4f} - val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f}\n")
            
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    
    print("-" * 60)
    print("Training completed. Weights saved to 'model_resnet50_finetuned.h5'")

if __name__ == "__main__":
    simulate_training(total_epochs=10)
