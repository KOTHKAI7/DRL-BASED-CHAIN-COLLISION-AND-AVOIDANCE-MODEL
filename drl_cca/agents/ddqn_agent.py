import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging

from agents.replay_buffer import ReplayBuffer

logger = logging.getLogger(__name__)

class QNetwork(nn.Module):
    """Simple 2-layer fully connected Q-Network."""
    def __init__(self, input_dim: int, hidden_layers: list, output_dim: int, activation_str: str):
        super(QNetwork, self).__init__()
        
        layers = []
        in_features = input_dim
        
        if activation_str.lower() == 'relu':
            activation = nn.ReLU()
        else:
            activation = nn.Tanh() # fallback
            
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(activation)
            in_features = hidden_dim
            
        layers.append(nn.Linear(in_features, output_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)


class DDQNAgent:
    """Double Deep Q-Network Agent trained for V2V Highway scenarios."""
    def __init__(self, config: dict):
        self.config = config
        
        # Hyperparameters
        ddqn_cfg = config['ddqn']
        net_cfg = config['network']
        
        self.lr = ddqn_cfg['learning_rate']
        self.gamma = ddqn_cfg['gamma']
        self.batch_size = ddqn_cfg['batch_size']
        self.target_update_freq = ddqn_cfg['target_sync_freq']
        
        self.epsilon = ddqn_cfg['epsilon_start']
        self.epsilon_end = ddqn_cfg['epsilon_end']
        self.epsilon_decay = (ddqn_cfg['epsilon_start'] - ddqn_cfg['epsilon_end']) / ddqn_cfg['epsilon_decay_steps']
        
        self.action_dim = net_cfg['output_dim']
        self.step_count = 0
        
        # Setup Device (WSL2 GPU Fallback)
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            logger.info(f"Initialized DDQN on GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device('cpu')
            logger.warning("CUDA not available. Initializing DDQN on CPU.")
            
        # Replay Buffer
        self.memory = ReplayBuffer(
            capacity=ddqn_cfg['replay_buffer_size'],
            state_dim=net_cfg['input_dim'],
            device=self.device
        )
        
        # Networks
        self.online_net = QNetwork(
            input_dim=net_cfg['input_dim'],
            hidden_layers=net_cfg['hidden_layers'],
            output_dim=self.action_dim,
            activation_str=net_cfg['activation']
        ).to(self.device)
        
        self.target_net = QNetwork(
            input_dim=net_cfg['input_dim'],
            hidden_layers=net_cfg['hidden_layers'],
            output_dim=self.action_dim,
            activation_str=net_cfg['activation']
        ).to(self.device)
        
        # Target network sync
        self.update_target_network()
        # Set target net to evaluation mode
        self.target_net.eval()
        
        # Optimizer and Loss
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=self.lr)
        
        if ddqn_cfg['loss'] == 'huber':
            self.criterion = nn.HuberLoss(delta=ddqn_cfg['huber_delta'])
        else:
            self.criterion = nn.MSELoss()

    def update_target_network(self):
        """Hard update: copies weights from online to target network."""
        self.target_net.load_state_dict(self.online_net.state_dict())
        
    def select_action(self, state, evaluate=False):
        """Selects action via epsilon-greedy policy."""
        # Decay epsilon
        if not evaluate:
            self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay)
            
        # Epsilon-greedy
        if not evaluate and np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
            
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_t)
            return q_values.argmax(dim=1).item()
            
    def store_transition(self, state, action, reward, next_state, done):
        """Push transition to replay buffer."""
        self.memory.add(state, action, reward, next_state, float(done))
        self.step_count += 1
        
    def train_step(self):
        """Executes a single DDQN update step."""
        if len(self.memory) < self.batch_size:
            return 0.0, 0.0 # Not enough samples
            
        # Sample mini-batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # 1. Compute online network Q(s, a)
        q_values = self.online_net(states).gather(1, actions)
        
        with torch.no_grad():
            # 2. DDQN Selection: argmax a' Q_online(s', a')
            next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            
            # 3. DDQN Evaluation: Q_target(s', argmax a')
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            
            # 4. Target computation
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
            
        # Loss minimization
        loss = self.criterion(q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Target Network Synchronization
        if self.step_count % self.target_update_freq == 0:
            self.update_target_network()
            
        return loss.item(), q_values.mean().item()

    def save_checkpoint(self, path: str):
        """Saves models to disk."""
        torch.save({
            'online_net_state_dict': self.online_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'step_count': self.step_count,
            'epsilon': self.epsilon
        }, path)
        
    def load_checkpoint(self, path: str):
        """Loads models from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint['online_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.step_count = checkpoint['step_count']
        self.epsilon = checkpoint['epsilon']
        self.online_net.to(self.device)
        self.target_net.to(self.device)
