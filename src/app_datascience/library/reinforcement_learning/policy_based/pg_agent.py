# src/app_datascience/library/reinforcement_learning/policy_based/pg_agent.py

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from src.app_datascience.library.wrappers.base_dl_wrapper import BaseDeepLearningWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "REINFORCE (Policy Gradient)",
    "family": "Policy-Based RL",
    "description": "Monte Carlo Policy Gradient agent that optimizes action probabilities directly.",
}


class ReinforceAgentWrapper(BaseDeepLearningWrapper):
    """
    Standardized wrapper for REINFORCE Policy Gradient agents.

    This class leverages TensorFlow to implement a Monte Carlo Policy Gradient
    approach, optimizing the policy network by directly increasing the
    probability of actions that result in higher cumulative rewards.
    """

    def __init__(self):
        """
        Initializes the Reinforce agent wrapper[cite: 13].

        Sets the default task to 'reinforcement_learning' and identifies the
        backend engine as 'tf_reinforce'[cite: 13].
        """
        super().__init__()
        self.task = "reinforcement_learning"
        self.engine = "tf_reinforce"

    def _get_registry(self, model_id, state_shape=(4,), action_size=2):
        """
        Registry for Policy Gradient network architectures[cite: 13].

        Defines the neural network structures used to represent the agent's
        policy (mapping states to action probabilities)[cite: 13].

        Args:
            model_id (str): Unique identifier for the specific architecture
                variant[cite: 13].
            state_shape (tuple): The shape of the input state space.
                Defaults to (4,)[cite: 13].
            action_size (int): The number of possible discrete actions.
                Defaults to 2[cite: 13].

        Returns:
            tf.keras.Model: An uncompiled Keras model representing the policy[cite: 13].
        """
        registry = {
            "reinforce_standard": models.Sequential(
                [
                    layers.Dense(24, input_shape=state_shape, activation="relu"),
                    layers.Dense(action_size, activation="softmax"),
                ]
            )
        }
        return registry.get(model_id, registry["reinforce_standard"])

    def run(self, payload: dict) -> dict:
        """
        Executes the initialization and setup for the Reinforce agent[cite: 13].

        Workflow:
        1. Identifies the requested model architecture from the payload[cite: 13].
        2. Builds the policy network using the internal registry[cite: 13].
        3. Marks the agent as initialized and ready for training episodes[cite: 13].

        Args:
            payload (dict): Configuration dictionary containing:
                - model_info (dict): Must include the 'id' for the architecture[cite: 13].

        Returns:
            dict: A status dictionary confirming successful agent initialization[cite: 13].
        """
        model_id = payload["model_info"]["id"]

        # Build the model based on provided ID; currently defaults to standard shape[cite: 13]
        self.model = self._get_registry(model_id, state_shape=(4,), action_size=2)

        self.is_fitted = True  # Model is initialized and ready for the training loop[cite: 13]
        return {"status": "Success", "engine": self.engine}
