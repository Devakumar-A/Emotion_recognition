# 🧠 Real EEG Emotion Monitoring Project: File Guide

Welcome! This guide explains every file and folder in this project in simple terms, perfect for beginners or for explaining to a panel.

---

## 📂 Core Folders

### `templates/`
This folder contains the **Web Pages** (HTML). These are what you actually see in your browser.
*   **`login.html`**: The first page you see. It lets patients and doctors sign in.
*   **`patient_dashboard.html`**: The main screen for patients. It shows the real-time brainwaves, the "Digital Twin" brain map, and the emotion detection results.
*   **`doctor_dashboard.html`**: The control center for doctors. It shows a list of all patients and their current emotional states.
*   **`intake.html`**: A simple form patients fill out when they first sign up (Age, Gender, Condition).
*   **`report_template.html`**: The design used when you click "Download Report" to save a PDF of the session.

### `models/`
This is the **"Brain"** of the project. It stores the AI files.
*   **`best_brain_model_v2.pth`**: This is the actual AI model (trained using PyTorch). It "knows" how to turn 105 numbers into an emotion like "Happy" or "Fear".
*   **`scaler_v2.pkl`**: Before giving data to the AI, we have to "scale" it (like resizing a picture). This file handles that.
*   **`X_features_v2.npy`**: A small snippet of real brain data used to feed the live demo so you see real signals.

### `static/`
Contains "static" assets like images or custom CSS styles that don't change.

### `notebooks_and_scripts/`
This is the **Workshop**. It contains the tools used to build the AI, like feature extraction and the original training data.

---

## 📄 Main Files

### `app.py`
**The Engine.** This is the most important file. It connects the "Brain" (AI) to the "Body" (Web Pages). It handles:
1.  Running the web server.
2.  Connecting to the Firebase database.
3.  Taking brain data and asking the AI "What emotion is this?".
4.  Sending alerts to Telegram if a patient is in trouble.

### `10000_Test_Inputs.csv`
**The Practice Book.** A massive list of 10,000 real brainwave samples. You can use this with the "Manual Prediction" button to test the AI.

### `proof_of_accuracy.png`
**The Evidence.** A chart (Confusion Matrix) that proves the AI is over 97% accurate. Show this to your panel members!

### `serviceAccountKey.json`
**The Key.** A secret file that lets the project securely talk to your Firebase Database.

### `run_app.bat`
**The Quick Start.** A shortcut file. Double-clicking this starts the whole project automatically so you don't have to type commands.

---

## ⚙️ Helper Scripts

*   **`fine_tune.py`**: A script that makes the AI smarter over time by learning a specific patient's unique brain patterns.
*   **`create_doctor.py`**: A tiny tool to quickly add a new Doctor account to the system.
*   **`.gitignore`**: Tells GitHub to ignore "junk" files (like temporary computer folders) when you upload your code.

---

## 📊 Summary of Metrics (For Panel Members)
When a panel member asks what the numbers mean:
1.  **Alpha**: Relaxed brain activity. (8-13 Hz)
2.  **Beta**: Active thinking or focus. (14-30 Hz)
3.  **Gamma**: Fast activity, usually associated with Fear or Anxiety. (30+ Hz)
4.  **Entropy**: How chaotic the signal is (high = stress, low = calm).
5.  **Coherence**: How well different parts of the brain are working together.
