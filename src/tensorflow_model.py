import tensorflow as tf
from preprocess import load_data
from sklearn.model_selection import train_test_split

X, y, _ = load_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
model.fit(X_train, y_train, epochs=5, batch_size=32)
model.evaluate(X_test, y_test)