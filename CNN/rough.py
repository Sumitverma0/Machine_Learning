import tensorflow as tf

model = tf.keras.models.load_model("dog_cat_cnn_model.h5")
model.summary()
