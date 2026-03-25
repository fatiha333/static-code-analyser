# 🔍 Static Code Analyzer

A Python-based **Static Code Analyzer** that scans source code to detect **security vulnerabilities, bugs, and code quality issues** without executing the program.

---

## 📌 Overview

This project analyzes Python source files using static analysis techniques. It identifies potential issues such as:

* 🔐 Security vulnerabilities (e.g., SQL injection, hardcoded credentials)
* 🐞 Logical errors and unsafe coding patterns
* ⚠️ Code quality and style issues

The analyzer uses predefined rules and pattern matching to evaluate the code.

---

## 🚀 Features

* ✔ Detects common security vulnerabilities
* ✔ Identifies unsafe coding practices
* ✔ Provides categorized issue severity:

  * 🔴 Critical
  * 🟠 High
  * 🟡 Medium
  * 🔵 Low
* ✔ Generates a structured analysis report
* ✔ Easy to run via command line

---

## 🛠️ Technologies Used

* **Python 3.10+**
* Built-in modules:

  * `ast` (Abstract Syntax Tree parsing)
  * `re` (Regular expressions)

---

## 📂 Project Structure

```
static_code_analyzer/
│
├── analyzer.py              # Main entry point
├── sample_vulnerable.py     # Sample test file
│
├── core/                    # Core parsing logic
├── analysis/                # Analysis engine
├── rules/                   # Detection rules
│
└── output/                  # Generated reports (if any)
```

---

## ⚙️ Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/fatiha333/static-code-analyser.git
cd static-code-analyser
```

---

### 2️⃣ Ensure Python version

```bash
python3 --version
```

👉 Requires **Python 3.10 or higher**

---

## ▶️ How to Run

### Analyze sample file

```bash
python3.11 analyzer.py sample_vulnerable.py
```

---

### Analyze your own file

```bash
python3.11 analyzer.py your_file.py
```

---

## 📊 Example Output

```
📊 ANALYSIS REPORT
Score: 0/100 | Grade: F

Issues Found: 61
- Critical: 5
- High: 1
- Medium: 2
- Low: 16
```

---

## 🚨 Detected Vulnerabilities

The analyzer can detect:

* 🔴 Hardcoded credentials
* 🔴 SQL Injection risks
* 🔴 Unsafe deserialization (`pickle.loads`)
* 🔴 Command injection (`subprocess shell=True`)
* ⚠️ Poor coding practices

---

## 🧠 How It Works

1. Parses Python code into an Abstract Syntax Tree (AST)
2. Applies rule-based analysis
3. Matches patterns for vulnerabilities
4. Generates a report with severity levels

---

## 📈 Future Improvements

* Add GUI interface
* Support more programming languages
* Export reports in JSON/PDF
* Improve detection accuracy

---

## 🤝 Contribution

Contributions are welcome!
Feel free to fork the repository and submit pull requests.

---



---

## 📜 License

This project is for educational purposes.
