"""Extract training metrics from fold_0 checkpoint."""
import torch
import json
import numpy as np
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "nnUNet_results" / "Dataset001_XXY" / "nnUNetTrainer__nnUNetPlans__3d_fullres" / "fold_0"
CKPT = RESULTS_DIR / "checkpoint_final.pth"

ckpt = torch.load(str(CKPT), map_location='cpu', weights_only=False)
logging = ckpt['logging']

# Extract key metrics
data = {
    'current_epoch': ckpt['current_epoch'],
    'best_ema': float(ckpt['_best_ema']),
    'trainer_name': ckpt['trainer_name'],
    'final_mean_fg_dice': float(logging['mean_fg_dice'][-1]),
    'final_ema_fg_dice': float(logging['ema_fg_dice'][-1]),
    'final_train_loss': float(logging['train_losses'][-1]),
    'final_val_loss': float(logging['val_losses'][-1]),
    'final_dice_per_class': [float(x) for x in logging['dice_per_class_or_region'][-1]],
    'total_training_time_s': logging['epoch_end_timestamps'][-1] - logging['epoch_start_timestamps'][0],
}

class_names = ['stone', 'gland', 'lower_skull', 'upper_skull', 'upper_teeth', 'lower_teeth',
               'left_ear', 'left_eye', 'right_ear', 'right_eye']

# Sample every 50 epochs for plotting
sample_every = 50
data['sampled_epochs'] = list(range(0, 1000, sample_every))
data['sampled_mean_fg_dice'] = [float(logging['mean_fg_dice'][i]) for i in range(0, 1000, sample_every)]
data['sampled_ema_fg_dice'] = [float(logging['ema_fg_dice'][i]) for i in range(0, 1000, sample_every)]
data['sampled_train_losses'] = [float(logging['train_losses'][i]) for i in range(0, 1000, sample_every)]
data['sampled_val_losses'] = [float(logging['val_losses'][i]) for i in range(0, 1000, sample_every)]
for ci, name in enumerate(class_names):
    data[f'sampled_dice_{name}'] = [float(logging['dice_per_class_or_region'][i][ci]) for i in range(0, 1000, sample_every)]

# Last 10 epochs
data['last10_epochs'] = list(range(990, 1000))
data['last10_mean_fg_dice'] = [float(logging['mean_fg_dice'][i]) for i in range(990, 1000)]
data['last10_dice_per_class'] = [[float(x) for x in logging['dice_per_class_or_region'][i]] for i in range(990, 1000)]

# Compute effective mean (excluding zero-Dice classes)
active_classes = [i for i in range(10) if float(logging['dice_per_class_or_region'][-1][i]) > 0.01]
data['active_class_indices'] = active_classes
data['active_class_names'] = [class_names[i] for i in active_classes]
data['final_effective_mean_fg_dice'] = float(np.mean([float(logging['dice_per_class_or_region'][-1][i]) for i in active_classes]))

# Save
output_path = RESULTS_DIR / "training_metrics.json"
with open(output_path, 'w') as f:
    json.dump(data, f, indent=2)

print(f'Saved to {output_path}')
print(f'Total training time: {data["total_training_time_s"]/3600:.2f} hours')
print(f'Best EMA Dice: {data["best_ema"]:.4f}')
print(f'Final effective mean Dice (excluding absent classes): {data["final_effective_mean_fg_dice"]:.4f}')
print(f'Final per-class Dice:')
for name, dice in zip(class_names, data['final_dice_per_class']):
    print(f'  {name}: {dice:.4f}')
print(f'Active classes: {data["active_class_names"]}')