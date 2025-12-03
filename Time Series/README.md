
# 📊 Time Series Forecasting: Dense → RNN → LSTM

## 🚀 Why This Project Matters
Recruiters and hiring managers want to see **evidence of growth, clarity, and technical depth**.  
This repo is designed as a **showcase project**: it demonstrates how different neural architectures handle forecasting tasks, with clear storytelling, visuals, and quantitative evaluation.

---

## 🔹 What You’ll Find Here
- **Synthetic Time Series Creation**  
  Baseline + linear trend + seasonality + random noise.
- **Data Engineering**  
  Sliding window transformation for supervised learning.
- **Model Evolution**  
  - **Dense Network** → captures short‑term dependencies.  
  - **Simple RNN** → introduces sequential memory.  
  - **Bidirectional LSTM** → handles long‑term dependencies effectively.  
- **Forecasting & Evaluation**  
  Rolling predictions aligned with validation data, plus MAE/RMSE metrics and error distribution plots.

---

## 📂 Repo Structure
```
time-series-forecasting/
│── dense_network.py        # Dense feedforward forecasting
│── rnn_forecasting.py      # Simple RNN forecasting
│── lstm_forecasting.py     # Bidirectional LSTM forecasting
│── README.md               # Project overview
│── requirements.txt        # Dependencies
```

---

## 📊 Results Comparison

| Model        | Strengths                          | Limitations                          | Typical MAE / RMSE* |
|--------------|------------------------------------|--------------------------------------|---------------------|
| Dense        | Simple, fast, easy to implement    | Weak at capturing sequential context | ~X.XXX / ~Y.YYY     |
| RNN          | Learns sequential dependencies     | Struggles with long‑term memory      | ~X.XXX / ~Y.YYY     |
| LSTM         | Handles long‑term dependencies     | More complex, slower training        | ~X.XXX / ~Y.YYY     |

\* Replace with your actual run results.

---

## 📝 Executive Summary
This project highlights:
- Strong **data engineering skills** (windowing, batching, shuffling).  
- Clear **modeling workflow** with TensorFlow/Keras.  
- Balanced **storytelling + quantitative evaluation**.  

👉 Recruiter takeaway: *Progression from Dense → RNN → LSTM shows both breadth and depth in time series modeling. Even simple models can capture short‑term dependencies, while advanced architectures like LSTMs excel at long‑term forecasting.*

---

## ⚙️ Tech Stack
- Python 3.x  
- TensorFlow / Keras  
- NumPy, Matplotlib, Seaborn  
- scikit‑learn (for evaluation metrics)

---

## 📌 How to Run
```bash
# Clone repo
git clone https://github.com/yourusername/time-series-forecasting.git
cd time-series-forecasting

# Install dependencies
pip install -r requirements.txt

# Run scripts
python dense_network.py
python rnn_forecasting.py
python lstm_forecasting.py
```

---

## 🎯 Next Steps
- Experiment with **GRU** networks for efficiency.  
- Tune hyperparameters (learning rate, window size).  
- Apply pipeline to **real‑world datasets** (finance, weather, IoT).  

---

## 💡 Recruiter Note
This repo is structured to be **read like a case study**. Each script is self‑documenting, with humanoid comments, clear plots, and executive summaries. It demonstrates not just coding ability, but also **communication, clarity, and progression** — the traits that make a strong engineer.

