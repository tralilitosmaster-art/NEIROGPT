
from flask import Flask, request, jsonify, render_template
from threading import Thread
from model import NeuroTransformer
from tokenizer import BPETokenizer
import torch
import os
import time

app = Flask(__name__)

MODEL_PATH = "model.pt"
TOKENIZER_PATH = "tokenizer.json"

training_status = {
    "running": False,
    "epoch": 0,
    "loss": 0.0,
    "progress": 0
}

dataset = []

phrases = [
    "Привет как дела",
    "Что ты умеешь",
    "Расскажи шутку",
    "Что такое Python",
    "Что такое нейросеть",
    "Как создать сайт",
    "Объясни Flask",
    "Объясни Transformer",
    "Ты любишь музыку",
    "Расскажи про космос"
]

for i in range(50):
    for p in phrases:
        dataset.append(f"{p} номер {i}")

tokenizer = BPETokenizer()

if os.path.exists(TOKENIZER_PATH):
    tokenizer.load(TOKENIZER_PATH)
else:
    tokenizer.build_vocab(dataset)
    tokenizer.save(TOKENIZER_PATH)

vocab_size = len(tokenizer.word2id)

model = NeuroTransformer(
    vocab_size=vocab_size,
    d_model=128,
    nhead=4,
    num_layers=2
)

if os.path.exists(MODEL_PATH):
    model.load(MODEL_PATH)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss(ignore_index=0)

def train_model():
    global training_status

    training_status["running"] = True

    for epoch in range(1, 6):
        total_loss = 0

        for idx, text in enumerate(dataset):

            ids = tokenizer.encode(text)

            x = torch.tensor([ids[:-1]], dtype=torch.long)
            y = torch.tensor([ids[1:]], dtype=torch.long)

            optimizer.zero_grad()

            output = model(x)

            loss = criterion(
                output.view(-1, vocab_size),
                y.view(-1)
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            training_status["progress"] = int((idx / len(dataset)) * 100)

        training_status["epoch"] = epoch
        training_status["loss"] = round(total_loss / len(dataset), 4)

        model.save(MODEL_PATH)

        time.sleep(0.3)

    training_status["running"] = False
    training_status["progress"] = 100

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/train", methods=["POST"])
def train():
    if not training_status["running"]:
        Thread(target=train_model).start()

    return jsonify({"status": "started"})

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    text = data.get("message", "")

    encoded = tokenizer.encode(text)

    x = torch.tensor([encoded], dtype=torch.long)

    generated = model.generate(
        x,
        max_new_tokens=20,
        temperature=0.9
    )

    response = tokenizer.decode(generated[0].tolist())

    return jsonify({
        "response": response
    })

@app.route("/api/model_status")
def status():
    return jsonify(training_status)

@app.route("/api/create_vocab", methods=["POST"])
def create_vocab():
    tokenizer.build_vocab(dataset)
    tokenizer.save(TOKENIZER_PATH)

    return jsonify({
        "status": "ok",
        "vocab_size": len(tokenizer.word2id)
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
