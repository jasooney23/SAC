import torch
from torch import nn as nn
from sac.nets import ActorNet, QNet
import config as cfg, sac.utils as utils

class Agent:
    def __init__(self, input_shape, actions: int, hidden_layers=2, layer_size=64, activation=nn.ELU):
        self.input_shape = input_shape
        self.actions = actions
        self.hidden_layers = hidden_layers
        self.layer_size = layer_size
        self.activation = activation

        self.actor = ActorNet(input_shape, actions, hidden_layers, layer_size, activation)
        self.q1 = QNet(input_shape, actions, hidden_layers, layer_size, activation)
        self.q2 = QNet(input_shape, actions, hidden_layers, layer_size, activation)
        self.q1_target = QNet(input_shape, actions, hidden_layers, layer_size, activation)
        self.q2_target = QNet(input_shape, actions, hidden_layers, layer_size, activation)

        self.nets = [self.actor, self.q1, self.q2, self.q1_target, self.q2_target]
        self.q_nets = [self.q1, self.q2]

    def update_target_nets(self, tau=0.01):
        """ Update parameters using a moving average """
        with torch.no_grad():
            for new_param, ema_param in zip(self.q1.parameters(), self.q1_target.parameters()):
                ema_param.mul_(1 - tau)
                ema_param.add_(tau * new_param.data)
            for new_param, ema_param in zip(self.q2.parameters(), self.q2_target.parameters()):
                ema_param.mul_(1 - tau)
                ema_param.add_(tau * new_param.data)

    def get_action(self, state: torch.Tensor, clamp: bool = True):
        """ Sample action from policy, clamp = true when sampling for environment step, false
            when sampling for training step """
        self.set_eval()

        act_mean, act_logstd = self.actor(state)
        act_logstd = utils.TanhClamp(*cfg.logstd_range)(act_logstd)  # clamp log std to avoid extreme values
        act_std = torch.exp(act_logstd) + cfg.eps  # add small value to avoid log(0)

        act_mean = utils.TanhClamp(cfg.raw_mean_range[0], cfg.raw_mean_range[1])(act_mean)  # clamp raw mean to avoid extreme values
        actions = act_mean + act_std * torch.randn_like(act_mean) # reparam trick

        if clamp:
            actions = torch.tanh(actions)
            actions = actions * cfg.max_action

        return actions, act_mean, act_std

    def set_eval(self):
        [net.eval() for net in self.nets]

    def set_train(self):
        [net.train() for net in self.nets]

    def save(self, path: str):
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'q1_state_dict': self.q1.state_dict(),
            'q2_state_dict': self.q2.state_dict(),
            'q1_target_state_dict': self.q1_target.state_dict(),
            'q2_target_state_dict': self.q2_target.state_dict(),
        }, path + "model_weights.pt")

    def load(self, path: str):
        checkpoint = torch.load(path + "model_weights.pt", weights_only=False)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.q1.load_state_dict(checkpoint['q1_state_dict'])
        self.q2.load_state_dict(checkpoint['q2_state_dict'])
        self.q1_target.load_state_dict(checkpoint['q1_target_state_dict'])
        self.q2_target.load_state_dict(checkpoint['q2_target_state_dict'])

        # Set target networks to eval mode
        self.set_eval()