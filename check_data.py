from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset(repo_id="local/practice3", root="dataset/test_5")

print(dataset.meta.total_episodes)  # 5
print(dataset.meta.total_frames)    # ~200
print(dataset.meta.fps)             # 20

sample = dataset[0]
print(sample.keys())
print(sample['observation.images.front'].shape)
print(sample['action'].shape)
