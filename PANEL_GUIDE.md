# 🧠 NeuroSense: Real EEG Emotion Monitoring Presentation Guide

This document is your "Secret Weapon" for your panel presentation. It explains everything in simple terms.

---

## 📂 1. File Guide (Why do we have these files?)

*   **`app.py` (The Manager)**: This is the engine. It runs the website, connects to the database, and coordinates between the AI and the user.
*   **`models/` (The Brain)**: 
    *   `best_brain_model_v2.pth`: This is the "Knowledge" file. It has already learned how to recognize emotions from millions of brainwave patterns.
    *   `scaler_v2.pkl`: Think of this as a "Filter." It cleans and prepares the raw data so the AI can understand it easily.
*   **`templates/` (The Design)**: Contains the HTML pages (what the user sees).
*   **`static/` (The Animations)**: Contains the CSS and JavaScript that make the EEG waves move and the brain map light up.
*   **`requirements.txt` (The Setup)**: A list of libraries the computer needs to run this project.
*   **`10000_Test_Inputs.csv` (The Test Library)**: A collection of real brainwave data used to demonstrate the AI during the presentation.

---

## 🔄 2. The Detailed Workflow (How data moves)

When you run the project, the data follows this path:

1.  **INPUT**: Raw EEG data is read from the headset (or simulated from the CSV file). This data represents electrical microvolts from the brain.
2.  **PRE-PROCESSING**: The `app.py` script takes those raw numbers and uses the `scaler_v2.pkl` to make them "standard" (normalizing them so the AI doesn't get confused by big numbers).
3.  **AI INFERENCE**: The scaled data is sent into the **ResNet-MLP Model** (`.pth` file). The AI looks at the patterns and says, *"This pattern looks 97% like someone who is Happy."*
4.  **DASHBOARD UPDATE**: The AI's decision is sent to your web browser. 
    *   The **Digital Twin** brain lights up in the specific region (e.g., Frontal for Happy).
    *   The **Real-time Metrics** (Alpha, Beta) update to show the brain's energy levels.
5.  **SAFETY ALERT**: If the AI detects "Fear" or "Anxiety" for more than 10 seconds, `app.py` automatically sends a **Telegram notification** to the doctor's phone.

---

## 📊 3. The Dataset (Where did the knowledge come from?)

If the panel asks where the data came from:
> "We used a combination of two world-class research datasets: **DREAMER** and **SEED-IV**. These datasets contain thousands of EEG recordings from people watching emotional movies. Our AI studied these datasets for hours to learn the difference between emotions like Happy, Sad, and Anxiety."

### **Q: Why is the dataset not in the final folder?**
**Answer**: Because we have already **Trained** the model. 
*   The dataset is like a **1,000-page textbook**.
*   The `.pth` file is like the **Student's Memory** after reading the textbook.
*   We don't need the textbook anymore to pass the exam! This makes the project much faster and smaller.

---

## ❓ 4. Potential Panel Questions & Professional Answers

**Q1: What is the accuracy of your model?**
*   **Answer**: The model achieved an accuracy of **97.4%** on the validation set. We have included the `proof_of_accuracy.png` chart to verify this.

**Q2: What techniques did you use?**
*   **Answer**: We used **Deep Learning** with a **ResNet-MLP architecture**. We also used **Few-Shot Transfer Learning** for the "Fine-Tuning" feature, which allows the AI to adapt to a new patient's brain in just a few seconds.

**Q3: Why 14 channels?**
*   **Answer**: We use the standard 10-20 international system. 14 channels allow us to monitor the **Frontal Lobe** (emotions), the **Temporal Lobe** (memory/anxiety), and the **Parietal Lobe** (sensory data) all at once.

**Q4: How is this helpful for paralyzed patients?**
*   **Answer**: For patients who cannot move or speak (Locked-in Syndrome), this project acts as a **Neural Interface**. It detects their needs and emotional distress directly from their brain, ensuring they are never left in pain or fear without the doctor knowing.
