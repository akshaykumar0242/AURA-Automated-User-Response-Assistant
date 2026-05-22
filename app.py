from flask import Flask, render_template, request, jsonify
from sentence_transformers import SentenceTransformer, util
import json
import sqlite3
import numpy as np
from datetime import datetime

app = Flask(__name__)

# 1. Advanced AI Model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Database Integration (Mark Booster)
def init_db():
    conn = sqlite3.connect('quickquery_logs.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS chats 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, user_input TEXT, bot_reply TEXT, confidence REAL, timestamp TEXT)''')
    conn.commit()
    conn.close()

init_db()

# 3. Knowledge Base
with open('data.json', 'r') as f:
    knowledge_base = json.load(f)

all_q = []
q_to_a = {}
for item in knowledge_base:
    for q in item['questions']:
        all_q.append(q)
        q_to_a[q] = item['answer']

q_embeddings = model.encode(all_q, convert_to_tensor=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    user_query = request.json.get("message")
    u_emb = model.encode(user_query, convert_to_tensor=True)
    scores = util.cos_sim(u_emb, q_embeddings)[0]
    best_idx = np.argmax(scores.tolist())
    confidence = round(scores[best_idx].item() * 100, 2)
    
    if confidence > 45:
        reply = q_to_a[all_q[best_idx]]
    else:
        reply = "I'm analyzing that. Currently, this query is outside my primary training data. I have logged it for system updates."

    # Save to Database
    conn = sqlite3.connect('quickquery_logs.db')
    c = conn.cursor()
    c.execute("INSERT INTO chats (user_input, bot_reply, confidence, timestamp) VALUES (?, ?, ?, ?)", 
              (user_query, reply, confidence, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

    return jsonify({"reply": reply, "confidence": f"{confidence}%", "status": "Stable"})

if __name__ == '__main__':
    app.run(debug=True, port=5000)