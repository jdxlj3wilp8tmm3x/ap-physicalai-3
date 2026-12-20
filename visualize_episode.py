import numpy as np
import matplotlib.pyplot as plt

data = np.load('dataset/demo/episode_0000.npz')
images = data['obs']
actions = data['actions']
print(f"Images shape: {images.shape}, Actions shape: {actions.shape}")

steps = [0, 10, 20, 30]
fig, axes = plt.subplots(1, len(steps), figsize=(15, 5))
for i, step in enumerate(steps):
    if step < len(images):
        axes[i].imshow(images[step])
        axes[i].set_title(f"Step {step}")
        axes[i].axis('off')

        vec = np.array2string(actions[step], precision=2, suppress_small=True)
        print(f"Step {step:>3}: action = {vec}")

plt.savefig('episode_frames.png')
