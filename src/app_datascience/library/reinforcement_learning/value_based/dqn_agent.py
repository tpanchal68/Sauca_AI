# src/app_datascience/library/reinforcement_learning/value_based/dqn_agent.py

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from collections import deque
from src.app_datascience.library.wrappers.base_dl_wrapper import BaseDeepLearningWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Deep Q-Network (DQN)",
    "family": "Value-Based RL",
    "description": "Deep Q-Network agent using Experience Replay and Target Networks to learn optimal action-value functions.",
}


class DQNAgentWrapper(BaseDeepLearningWrapper):
    """
    Standardized wrapper for Deep Q-Network (DQN) agents.

    This class leverages TensorFlow to implement a value-based reinforcement
    learning agent. It includes an experience replay buffer to store past
    transitions, which helps break correlation in training data and improves
    convergence stability.
    """

    def __init__(self):
        """
        Initializes the DQN agent wrapper.

        Sets the task to 'reinforcement_learning', identifies the backend
        engine as 'tf_dqn', and initializes a double-ended queue (deque)
        for experience replay with a maximum capacity of 2000 transitions[cite: 14].
        """
        super().__init__()
        self.task = "reinforcement_learning"
        self.engine = "tf_dqn"
        self.memory = deque(maxlen=2000)

    def _get_registry(self, model_id, state_shape=(4,), action_size=2):
        """
        Registry for various DQN neural network architectures[cite: 14].

        Args:
            model_id (str): Unique identifier for the requested architecture
                ('dqn_standard' or 'dqn_dense')[cite: 14].
            state_shape (tuple): The dimensions of the environment's state
                space. Defaults to (4,)[cite: 14].
            action_size (int): The number of possible discrete actions the
                agent can take. Defaults to 2[cite: 14].

        Returns:
            tf.keras.Model: An uncompiled Keras Sequential model representing
                the Q-function approximator[cite: 14].
        """
        registry = {
            "dqn_standard": models.Sequential(
                [
                    layers.Dense(24, input_shape=state_shape, activation="relu"),
                    layers.Dense(24, activation="relu"),
                    layers.Dense(action_size, activation="linear"),
                ]
            ),
            "dqn_dense": models.Sequential(
                [
                    layers.Dense(64, input_shape=state_shape, activation="relu"),
                    layers.Dense(64, activation="relu"),
                    layers.Dense(32, activation="relu"),
                    layers.Dense(action_size, activation="linear"),
                ]
            ),
        }
        return registry.get(model_id, registry["dqn_standard"])

    def run(self, payload: dict) -> dict:
        """
        Executes the initialization and compilation of the DQN agent[cite: 14].

        Workflow:
        1. Retrieves the architecture ID from the payload[cite: 14].
        2. Builds the neural network from the internal registry[cite: 14].
        3. Compiles the model using Mean Squared Error (MSE) loss and the
           Adam optimizer[cite: 14].
        4. Marks the agent as fitted (initialized) and ready for interaction
           with an environment[cite: 14].

        Args:
            payload (dict): Configuration dictionary containing 'model_info'
                with the specific model 'id'[cite: 14].

        Returns:
            dict: A status summary confirming successful initialization and
                the engine type used[cite: 14].
        """
        model_id = payload["model_info"]["id"]

        # Build architecture from registry[cite: 14]
        self.model = self._get_registry(model_id, state_shape=(4,), action_size=2)

        # Compile with MSE loss as standard for Q-value regression[cite: 14]
        self.model.compile(loss="mse", optimizer=optimizers.Adam(learning_rate=0.001))

        self.is_fitted = True
        return {"status": "Success", "engine": self.engine}
