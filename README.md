
---

# Project Setup & Usage Guide

This project is built using **Python 3.12**.

---

## 1. Environment Setup

Follow the steps below to set up your development environment:

1. **Create a virtual environment**  
   ```bash
   python3 -m venv .venv
   ```
   It is recommended to create the `.venv` inside the project directory.

2. **Activate the virtual environment**  
   ```bash
   source .venv/bin/activate
   ```

3. **Install project dependencies**  
   ```bash
   pip install -r requirements.txt
   ```

> ⚠️ **Note:** Run all commands from the `/src` directory unless otherwise specified (Streamlit app excluded).

---

## 2. Training the Model

To train the model, run:

```bash
python -m train.train
```

The model checkpoint with the **lowest loss** will be automatically saved.

---

## 3. Running the Recommendation System

### A. Command-Line Interface (CLI)

Use the following command to generate recommendations:

```bash
python -m project.recommend.recommend [user_id] --top_k [number_of_recommendations] --path [model_path]
```

- **Default `top_k`:** 10  
- **Default model path:** `/project/models`

#### Examples

- ```bash
  python -m project.recommend.recommend 9
  ```
  Returns **10 recommendations** for `user_id=9`.

- ```bash
  python -m project.recommend.recommend 9 --top_k 5
  ```
  Returns **5 recommendations** for `user_id=9`.

- ```bash
  python -m project.recommend.recommend 9 --top_k 5 --path ../models/bert4rec.pt
  ```
  Returns **5 recommendations** for `user_id=9` using the specified model.

---

### B. FastAPI Application

Start the FastAPI server:

```bash
uvicorn project.app.fastapi_app:app --reload
```

Access recommendations in your browser based on link generated:

```
http://link/recommend/[user_id]
```

Example:

```
http://127.0.0.1:8000/recommend/9
```

---

### C. Streamlit Application

Run the Streamlit app:

```bash
PYTHONPATH=src streamlit run src/project/app/streamlit_app.py
```

> ⚠️ **Note:** Run this command from the **project root directory**, *not* from `/project/src`.

---