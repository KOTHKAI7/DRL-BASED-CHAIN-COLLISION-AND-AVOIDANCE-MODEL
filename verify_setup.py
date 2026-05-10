import tensorflow as tf
print("TensorFlow version:", tf.__version__)

import sionna
print("Sionna imported successfully")

# GPU check
print("GPU devices:", tf.config.list_physical_devices('GPU'))
