## An implementation of Soft Actor-Critic (SAC) from Haarnoja et al, 2018

Default hyperparameters & networks work well on a wide range of Gymnasium environments. Default environment is __Humanoid-v5__.

### To run a trained agent:
 - Add a saved model directory ```saved_agent/``` (containing ```model_weights.pt```; other files are ignored) to repo root directory
 - ```python run.py``` in root dir
 - The repository comes with a trained model for __Humanoid-v5__

### To train an agent:
 - Run ```python train.py``` in repo root directory
 - Available flags: ```--nogui```, ```--reset```

 The environment may be changed in ```sac/train.py```. State & action space info must be set in ```./config.py```.

### Requirements
 - PyTorch
 - NumPy
 - Gymnasium
 - Python
 - Computer
 