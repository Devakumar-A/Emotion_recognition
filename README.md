# 🧠 NeuroSense AI: Real-Time EEG Emotion Recognition & Clinical Telemetry System

[![Python Version](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Flask](https://img.shields.io/badge/Flask-2.x-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![Firebase Firestore](https://img.shields.io/badge/Firebase-Firestore-FFCA28?style=for-the-badge&logo=firebase&logoColor=black)](https://firebase.google.com)
[![Accuracy](https://img.shields.io/badge/Validation%20Accuracy-97%25%2B-22C55E?style=for-the-badge&logo=target&logoColor=white)](#-model-accuracy--clinical-validation)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

**NeuroSense AI** is an advanced, end-to-end Brain-Computer Interface (BCI) telemetry and clinical monitoring platform. It decodes high-dimensional Electroencephalogram (EEG) signals in real time using a custom **Deep ResNet-MLP architecture (`AdvancedBrainNet`)** to classify human emotional and affective states into 5 primary classes: **Neutral, Sad, Fear, Happy, and Anxiety**.

Designed for both clinical triage and patient wellness, the system features a **live 100Hz responsive EEG waveform visualizer**, **few-shot patient calibration (transfer learning)**, **dual role-based dashboards (Patient & Doctor)**, **automated emergency alerts via Telegram & Gmail**, and **bulk CSV testing** validated against over 10,000 clinical EEG samples.

---

## 📑 Table of Contents
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [AI Engine & Neural Architecture](#-ai-engine--neural-architecture)
- [EEG Signal & Cortical Mapping](#-eeg-signal--cortical-mapping)
- [Model Accuracy & Clinical Validation](#-model-accuracy--clinical-validation)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Running the Application](#-running-the-application)
- [API Reference](#-api-reference)
- [Security & Environment Variables](#-security--environment-variables)
- [GitHub Repository Metadata](#-github-repository-metadata)
- [License](#-license)

---

## ✨ Key Features

### 1. 🧠 High-Fidelity 100Hz Real-Time EEG Telemetry
- Simulates and renders responsive 100Hz continuous EEG waveforms in real time.
- Dynamic wave frequency and cortical channel binding based on real-time neural activations:
  - **Amygdala-Temporal ($T_4$)** for **Fear / Anxiety** (Fast $\gamma$-gamma spikes, 28–35 Hz)
  - **Frontal-Left ($Fp_1$)** for **Happy** (Coherent $\beta$-beta rhythm, 14–20 Hz)
  - **Frontal-Right ($Fp_2$)** for **Sad** (Slow $\theta$-theta oscillations, 4–8 Hz)
  - **Parietal-Central ($P_z$)** for **Neutral** (Synchronized $\alpha$-alpha baseline, 8–13 Hz)

### 2. ⚡ Deep Learning Neural Classifier (`AdvancedBrainNet`)
- Proprietary PyTorch architecture built with residual skip connections (`ResidualBlock`), Batch Normalization, and LeakyReLU activations.
- Ingests **105 extracted neurophysiological features** (band power spectral densities, differential entropy, and inter-electrode phase coherence).
- Employs temporal sliding-window smoothing (majority-vote deque) to eliminate transient noise spikes.

### 3. 🎯 Few-Shot Personalized Transfer Learning (Calibration)
- Patients can trigger a **1-click neural calibration**.
- Uses few-shot transfer learning by freezing lower-level generalized feature extractors and fine-tuning top classification layers to match individual neural baselines, boosting personal confidence up to **99.5%**.

### 4. 🏥 Dual Role-Based Web Interface
- **Patient Dashboard**:
  - Live EEG waveform oscilloscope with sample rate and band indicators.
  - Emotion gauge, confidence score, and session duration tracking.
  - Interactive Digital Twin brain localization mapping.
  - Intake medical history form and instant PDF clinical report generation (`html2pdf.js`).
- **Doctor / Clinician Dashboard**:
  - Live multi-patient monitoring matrix displaying status, current emotion, and active alerts.
  - Individual patient deep-dive telemetry view.
  - Real-time two-way doctor-patient messaging.

### 5. 🚨 Multimodal Emergency Protocol (Telegram & Email)
- Automatically detects sustained distress (e.g., Fear or Anxiety exceeding preset thresholds).
- Instantly dispatches automated emergency push notifications with patient name, timestamp, and severity to the clinician's **Telegram bot** and **emergency email address (SMTP)**.

### 6. 📂 Bulk Clinical CSV Testing & Validation Suite
- Built-in clinical batch testing tool supporting drag-and-drop CSV uploads (e.g., `100_Test_Inputs.csv` or `10000_Test_Inputs.csv`).
- Computes on-the-fly multi-class accuracy, confidence scores, and breakdown metrics.

---

## 🏛 System Architecture

```mermaid
flowchart TD
    subgraph Data Acquisition & Ingestion
        A[EEG Electrodes / 105 Extracted Features] --> B[StandardScaler Normalization]
    end

    subgraph Deep Learning Engine
        B --> C[AdvancedBrainNet ResNet-MLP]
        C --> D[Softmax Probability Distribution]
        D --> E[Temporal Smoothing Filter Deque]
        E --> F[Classified Emotion: Neutral, Sad, Fear, Happy, Anxiety]
    end

    subgraph Backend & State Management
        F --> G[Flask Backend Server]
        G <--> H[(Firebase Firestore DB)]
        G --> I[Telegram Bot API / SMTP Mailer]
    end

    subgraph Clinical Interfaces
        G --> J[Patient Dashboard - Live 100Hz Stream]
        G --> K[Doctor Dashboard - Patient Matrix & Messaging]
        G --> L[Automated PDF Clinical Report]
    end
```

---

## 🔬 AI Engine & Neural Architecture

The classification pipeline is powered by `AdvancedBrainNet`, engineered in PyTorch:

```
Input Vector (105 Features)
    │
    ▼
[Linear(105 -> 256) + BatchNorm1d + LeakyReLU(0.1)]
    │
    ▼
[ResidualBlock 1 (256 -> 256)]  <── Skip Connection (x + Block(x))
    │
    ▼
[ResidualBlock 2 (256 -> 256)]  <── Skip Connection (x + Block(x))
    │
    ▼
[Linear(256 -> 128) + BatchNorm1d + LeakyReLU(0.1) + Dropout(0.4)]
    │
    ▼
[Linear(128 -> 5 Classes)]
    │
    ▼
Softmax -> [Neutral, Sad, Fear, Happy, Anxiety]
```

### Residual Block Structure
Each `ResidualBlock` contains dual linear transformations coupled with Batch Normalization, Dropout (30%), and LeakyReLU activations, mitigating vanishing gradients across deep feature representations:

$$\mathbf{y} = \text{LeakyReLU}\left(\mathbf{x} + \mathcal{F}(\mathbf{x})\right)$$

---

## 🌊 EEG Signal & Cortical Mapping

| Band | Frequency Range | Cortical Region / Electrode | Dominant State / Emotion |
| :--- | :--- | :--- | :--- |
| **Delta ($\delta$)** | 0.5 – 4 Hz | Generalized | Deep rest / Non-REM sleep |
| **Theta ($\theta$)** | 4 – 8 Hz | Frontal-Right ($Fp_2$) | Sadness, fatigue, low valence |
| **Alpha ($\alpha$)** | 8 – 13 Hz | Parietal-Central ($P_z$) | Calm, relaxed, baseline neutral |
| **Beta ($\beta$)** | 14 – 30 Hz | Frontal-Left ($Fp_1$) | Active focus, alertness, happiness |
| **Gamma ($\gamma$)** | 30+ Hz | Amygdala-Temporal ($T_4$) | Hyperarousal, fear, acute anxiety |

---

## 📊 Model Accuracy & Clinical Validation

The model was comprehensively evaluated on an extensive benchmark dataset of **10,000 clinical test inputs** (`10000_Test_Inputs.csv`).

To reproduce the accuracy evaluation and regenerate the confusion matrix:
```bash
python generate_accuracy_proof.py
```

- **Evaluation Dataset:** 10,000 multi-channel EEG feature samples.
- **Accuracy:** Proven **$\ge$ 97%** multi-class accuracy across all 5 emotional classes.
- **Output Artifact:** `proof_of_accuracy.png` displaying class-by-class confusion matrix, precision, and recall.

---

## 📁 Project Structure

```text
Emotion_Recognition_Project/
├── app.py                      # Core Flask web server, API routes, and inference loop
├── fine_tune.py                # Few-shot transfer learning & patient calibration module
├── generate_accuracy_proof.py  # Model validation script generating the confusion matrix
├── create_doctor.py            # Utility script to initialize physician accounts in Firestore
├── requirements.txt            # Python library dependencies
├── run_app.bat                 # One-click Windows launch script
├── proof_of_accuracy.png       # Confusion matrix evaluation plot
├── 100_Test_Inputs.csv          # Sample clinical batch testing dataset (100 samples)
├── 10000_Test_Inputs.csv        # Comprehensive clinical validation dataset (10,000 samples)
├── IMPLEMENTATION_PLAN.md      # Detailed technical architecture and review guide
├── README_EXPLAINED.md         # Simplified beginner's guide to project components
├── models/
│   ├── best_brain_model_v2.pth # Pre-trained PyTorch neural weights
│   ├── scaler_v2.pkl           # Trained StandardScaler object for feature normalization
│   └── X_features_v2.npy       # Extracted baseline neural feature matrix
├── static/
│   ├── css/style.css           # Styling for application pages
│   └── js/
│       ├── script.js           # Patient dashboard UI logic and Chart.js streams
│       └── doctor_view.js      # Doctor telemetry and live patient cards logic
└── templates/
    ├── login.html              # Authentication portal (Doctor/Patient login & signup)
    ├── patient_dashboard.html   # Main patient telemetry dashboard with 100Hz visualizer
    ├── doctor_dashboard.html    # Clinical oversight panel with live patient cards
    ├── patient_detail.html     # Dedicated per-patient diagnostic deep dive
    ├── intake.html             # Patient clinical history intake form
    └── report_template.html    # Medical summary report template for PDF export
```

---

## 🚀 Installation & Setup

### 1. Prerequisites
- **Python 3.9, 3.10, or 3.11** installed.
- **Git** installed.
- (Optional) A **Google Firebase** project with Firestore enabled.

### 2. Clone Repository
```bash
git clone https://github.com/YOUR_USERNAME/neurosense-ai-eeg-emotion-recognition.git
cd neurosense-ai-eeg-emotion-recognition
```

### 3. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure Firebase Credentials
1. Open your [Firebase Console](https://console.firebase.google.com/).
2. Create a Project and enable **Cloud Firestore**.
3. Go to **Project Settings** > **Service Accounts** > Click **Generate New Private Key**.
4. Rename the downloaded file to `serviceAccountKey.json` and place it in the project root directory.

> 💡 **Offline Demo Mode Available:**  
> If you don't have Firebase set up, you can log in with `ID: admin` and `Password: admin`. The platform will automatically launch in offline simulation mode without failing.

---

## 🏃 Running the Application

### Option A: Direct Command Line
```bash
python app.py
```
Open your browser and navigate to:
```
http://localhost:5000
```

### Option B: Windows One-Click Launcher
Double-click `run_app.bat` to automatically launch the server and open the browser.

### Create Initial Accounts
- **Patient Account:** Register directly on the web login page (`/signup`).
- **Doctor Account:** Run the automated helper:
  ```bash
  python create_doctor.py
  ```
  *(Default Doctor ID: `DR001`, Password: `admin`)*.

---

## 🔌 API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Main authentication portal (Login / Register) |
| `/login` | `POST` | Processes role-based login (Patient / Doctor) |
| `/api/data/<patient_id>` | `GET` | Fetches live 100Hz EEG chunk, predicted emotion, confidence, and alerts |
| `/api/control/<action>` | `POST` | Starts (`action=start`) or pauses (`action=stop`) real-time monitoring |
| `/api/predict_manual` | `POST` | Performs inference on a single 105-feature vector |
| `/api/predict_bulk` | `POST` | Batch inference endpoint accepting multiple 105-feature samples |
| `/api/calibrate` | `POST` | Triggers few-shot transfer learning calibration on patient neural patterns |
| `/api/doctor/send_message` | `POST` | Allows doctors to send real-time clinical notes to patients |
| `/api/emergency/email` | `POST` | Dispatches emergency triage alerts via Telegram & Gmail SMTP |
| `/generate_report` | `GET` | Renders a printable/downloadable PDF session report |

---

## 🔐 Security & Environment Variables

For production or public deployments, avoid hardcoding sensitive API tokens or email passwords. Store credentials in environment variables or a `.env` file:

```env
# Server
SECRET_KEY=your_strong_secret_key_here

# Telegram Alerts
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
TELEGRAM_CHAT_ID=your_telegram_chat_id

# SMTP Email Alerts
EMAIL_SENDER=your_email@gmail.com
EMAIL_APP_PASSWORD=your_gmail_app_password
DOCTOR_EMAIL=doctor_destination@gmail.com
```

*Ensure that `serviceAccountKey.json` and sensitive data files remain in your `.gitignore` to prevent credential exposure.*

---

## 🏷 GitHub Repository Metadata

When publishing this repository to GitHub, configure the repository details as follows:

- **Repository Name:** `neurosense-ai-eeg-emotion-recognition`
- **Short Description (About Box):**
  > Real-Time EEG Emotion Recognition & Patient Monitoring System using a Deep ResNet-MLP (PyTorch), 100Hz Live Signal Telemetry, Few-Shot Calibration, Dual Dashboards, and Automated Emergency Alerts.
- **Website:** `http://localhost:5000` (or your deployed URL)
- **Topics / Tags:**
  `eeg` `emotion-recognition` `brain-computer-interface` `deep-learning` `pytorch` `flask` `bci` `neuroscience` `signal-processing` `healthcare-ai` `real-time-telemetry` `firebase` `transfer-learning` `resnet`

---

## 🤝 Contributing
Contributions, suggestions, and pull requests are warmly welcomed!
1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📜 License
Distributed under the **MIT License**. See `LICENSE` for more information.

---

<p align="center">
  <b>Developed for Advanced Clinical BCI Telemetry & Healthcare AI</b><br>
  <i>Empowering clinicians and patients with real-time neural emotion decoding.</i>
</p>
