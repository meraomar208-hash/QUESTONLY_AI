from flask import Flask, request, jsonify, render_template_string
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer, util
import os, PyPDF2, docx

# --- إعدادات النماذج
SIMILARITY_THRESHOLD = 0.85
model_name = "MIIB-NLP/Arabic-question-generation"
similarity_model_name = "sentence-transformers/distiluse-base-multilingual-cased-v2"

# تحميل النماذج
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
similarity_model = SentenceTransformer(similarity_model_name)

app = Flask(__name__)

# --- دالة استخراج النص من الملفات
def extract_text_from_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    text = ""

    if ext == ".pdf":
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    elif ext == ".docx":
        doc = docx.Document(file_path)
        for para in doc.paragraphs:
            text += para.text + "\n"
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        raise ValueError("صيغة الملف غير مدعومة. استخدم PDF, TXT, أو DOCX.")
    
    return text.strip()

# --- دالة قياس التشابه
def is_similar(q1, q2):
    embeddings = similarity_model.encode([q1, q2], convert_to_tensor=True)
    similarity = util.pytorch_cos_sim(embeddings[0], embeddings[1]).item()
    return similarity >= SIMILARITY_THRESHOLD

# --- دالة توليد الأسئلة
def generate_questions(text, max_questions_target=None):
    # تحديد عدد الأسئلة تلقائيًا حسب طول النص إذا لم يُحدد
    num_words = len(text.split())
    if not max_questions_target:
        if num_words < 50:
            max_questions_target = 3
        elif num_words < 150:
            max_questions_target = 5
        else:
            max_questions_target = 10

    # تجهيز النص للنموذج
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    num_return_sequences = max_questions_target * 3  # توليد أكثر لتقليل التكرار

    # توليد الأسئلة
# --- دالة توليد الأسئلة (منقحة)
def generate_questions(text, max_questions_target=None):
    num_words = len(text.split())
    if not max_questions_target:
        if num_words < 50:
            max_questions_target = 3
        elif num_words < 150:
            max_questions_target = 5
        else:
            max_questions_target = 10

    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    num_return_sequences = max_questions_target * 4

    outputs = model.generate(
        inputs["input_ids"],
        max_length=128,
        do_sample=True,
        top_p=0.95,
        temperature=0.7,
        top_k=50,
        num_return_sequences=num_return_sequences,
        repetition_penalty=2.0
    )

    questions_raw = [tokenizer.decode(o, skip_special_tokens=True).strip() for o in outputs]
    valid_starts = ("ما", "من", "متى", "أين", "لماذا", "كيف")

    final_questions = []
    for q in questions_raw:
        q = q.replace("\n", " ").strip()
        if not q.endswith("؟"):
            q += "؟"

        # السماح بأي سؤال يحتوي 3 كلمات أو أكثر
        if len(q.split()) < 3:
            continue

        # منع التكرار
        if any(is_similar(q, existing_q) for existing_q in final_questions):
            continue

        final_questions.append(q)
        if len(final_questions) >= max_questions_target:
            break

    return final_questions
    num_words = len(text.split())
    if not max_questions_target:
        if num_words < 50:
            max_questions_target = 3
        elif num_words < 150:
            max_questions_target = 5
        else:
            max_questions_target = 10

    # تجهيز النص للنموذج
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    num_return_sequences = max_questions_target * 4  # نولد أكثر ونفلتر

    outputs = model.generate(
        inputs["input_ids"],
        max_length=128,
        do_sample=True,
        top_p=0.95,
        temperature=0.7,
        top_k=50,
        num_return_sequences=num_return_sequences,
        repetition_penalty=2.0
    )

    # استخراج النصوص
    questions_raw = [tokenizer.decode(o, skip_special_tokens=True).strip() for o in outputs]

    # أدوات التحقق
    valid_starts = ("ما", "من", "متى", "أين", "لماذا", "كيف")
    text_words = set(text.split())

    final_questions = []
    for q in questions_raw:
        q = q.replace("\n", " ").strip()

        # اجبار علامة الاستفهام
        if not q.endswith("؟"):
            q += "؟"

        # فلترة: لازم يبدأ بأداة استفهام
        if not q.startswith(valid_starts):
            continue

        # فلترة: لازم طول معقول
        if len(q.split()) < 4:
            continue

        # فلترة: لازم يحتوي كلمات من النص نفسه
        if not any(word in text_words for word in q.split()):
            continue

        # فلترة: منع التكرار باستخدام similarity
        if any(is_similar(q, existing_q) for existing_q in final_questions):
            continue

        final_questions.append(q)

        if len(final_questions) >= max_questions_target:
            break

    return final_questions

    # تحديد عدد الأسئلة تلقائيًا حسب طول النص إذا لم يُحدد
    num_words = len(text.split())
    if not max_questions_target:
        if num_words < 50:
            max_questions_target = 5
        elif num_words < 150:
            max_questions_target = 10
        else:
            max_questions_target = 20

    # توليد الأسئلة
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    num_return_sequences = max_questions_target * 5  # توليد أكثر لتقليل التكرار

    outputs = model.generate(
        inputs["input_ids"],
        max_length=128,
        do_sample=True,
        top_p=0.95,
        temperature=0.7,
        top_k=50,
        num_return_sequences=num_return_sequences,
        repetition_penalty=2.0
    )

    # تحويل النتائج لنصوص
    questions_raw = [tokenizer.decode(o, skip_special_tokens=True).strip() for o in outputs]

    # فلترة الأسئلة المكررة أو غير المنطقية
    final_questions = []
    for q in questions_raw:
        q = q.replace("\n", " ").strip()
        if not q.endswith('؟'):
            q += '؟'
        # تجاهل الأسئلة المكررة
        if any(is_similar(q, existing_q) for existing_q in final_questions):
            continue
        # تجاهل الأسئلة الغريبة جدًا (يمكن إضافة شروط إضافية هنا)
        if len(q.split()) < 3:  # مثال: تجنب الأسئلة القصيرة جدًا
            continue
        final_questions.append(q)
        if len(final_questions) >= max_questions_target:
            break

    return final_questions


# --- واجهة HTML ---
HTML_PAGE = """<!DOCTYPE html>
<html lang="ar">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>مولد الأسئلة بالذكاء الاصطناعي</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap-icons/font/bootstrap-icons.css" rel="stylesheet">
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;700&display=swap');

:root {
    --primary-color: #551349;
    --secondary-color: #f0f2f5;
    --text-color: #333;
    --light-text-color: #666;
    --border-color: #ddd;
    --bg-color: #fff;
    --purple-color: #430d3a;
}

body {
    font-family: 'Tajawal', sans-serif;
    background-color: var(--secondary-color);
    color: var(--text-color);
    direction: rtl;
    text-align: right;
    margin: 0;
    padding: 20px;
    display: flex;
    justify-content: center;
    min-height: 100vh;
}

.container {
    width: 100%;
    max-width: 850px;
    background-color: var(--bg-color);
    padding: 40px 20px 60px 20px;
    border-radius: 20px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08);
    border: 1px solid #eee;
    position: relative;
    box-sizing: border-box;
}

.logo {
    display: block;
    margin: 0 auto 30px auto;
    width: 100%;       
    max-width: 700px;   
    height: 120px;     
    object-fit: contain; 
}

.input-group { margin-bottom: 25px; }

label {
    display: block;
    margin-bottom: 8px;
    font-weight: bold;
    color: var(--light-text-color);
}

textarea {
    width: 100%;
    padding: 3px 12px;
    border: 2px solid var(--border-color);
    border-radius: 12px;
    box-sizing: border-box;
    font-size: 16px;
    resize: none;
    min-height: 30px;
    max-height: 100px;
    overflow-y: hidden;
    background-color: #fcfcfc;
    transition: border-color 0.3s, box-shadow 0.3s;
}

textarea:focus {
    border-color: var(--primary-color);
    box-shadow: 0 0 0 4px rgba(85, 19, 73, 0.1);
    outline: none;
}

.or-divider {
    text-align: center;
    margin: 20px 0;
    color: var(--light-text-color);
    position: relative;
}

.or-divider::before, .or-divider::after {
    content: '';
    position: absolute;
    top: 50%;
    width: 40%;
    height: 1px;
    background-color: var(--border-color);
}

.or-divider::before { right: 0; }
.or-divider::after { left: 0; }

.btn {
    font-family: 'Tajawal', sans-serif;
    display: block;
    width: 100%;
    padding: 16px;
    font-size: 1.2em;
    font-weight: bold;
    color: #fff;
    background-color: var(--primary-color);
    border: none;
    border-radius: 12px;
    cursor: pointer;
    transition: background-color 0.3s, transform 0.2s;
    margin-top: 30px;
}

.btn:hover { background-color: #430d3a; }
.btn:active { transform: scale(0.98); }

.file-input-container {
    position: relative;
    overflow: hidden;
    display: block;
    width: 100%;
}

.file-input-label {
    display: block;
    width: 100%;
    padding: 16px;
    font-size: 1.2em;
    font-weight: bold;
    text-align: center;
    color: var(--primary-color);
    background-color: rgba(85, 19, 73, 0.05);
    border: 2px dashed var(--primary-color);
    border-radius: 12px;
    cursor: pointer;
    transition: background-color 0.3s;
    box-sizing: border-box;
}

.file-input-label span {
    font-size: 1.5em;
    margin-left: 8px;
}

.file-input-label:hover { background-color: rgba(85, 19, 73, 0.15); }

#file-input {
    position: absolute; top: 0; right: 0;
    margin: 0; padding: 0; font-size: 20px;
    cursor: pointer; opacity: 0; width: 100%; height: 100%;
}

#questions { margin-top:30px; }

.action-buttons {
    position: absolute;
    top: 20px;
    left: 0;
    right: 0;
    display: flex;
    justify-content: space-between;
    padding: 0 10px;
    box-sizing: border-box;
}

.action-buttons button {
    background: none;
    border: none;
    font-size: 32px;
    cursor: pointer;
    padding: 0;
}

.action-buttons #history-btn i { color: #551349; }
.action-buttons #new-chat-btn i { color: #430d3a; }

#history-panel {
    position: absolute;
    top: 70px;
    left: 0;
    width: 100%;
    max-height: 300px;
    background-color: #fff;
    border: 2px solid var(--purple-color);
    border-radius: 12px;
    padding: 15px;
    overflow-y: auto;
    display: none;
    box-shadow: 0 5px 20px rgba(0,0,0,0.2);
    z-index: 999;
}

#history-panel h4 {
    margin-top: 0;
    color: var(--purple-color);
}

#history-panel ul { padding-left: 20px; margin:0; }
#history-panel li { margin-bottom: 10px; font-size: 0.9em; cursor:pointer; }

@media (max-width: 768px) {
    .container { padding: 30px 15px 60px 15px; }
    .action-buttons button { font-size: 28px; }
    .btn { font-size: 1em; padding: 14px; }
    .file-input-label { font-size: 1em; padding: 14px; }
}

@media (max-width: 480px) {
    .action-buttons button { font-size: 24px; }
    .btn { font-size: 0.95em; padding: 12px; }
    .file-input-label { font-size: 0.95em; padding: 12px; }
}
</style>
</head>
<body>
<div class="container">
<img src="static\Q.logo.png" alt="شعار مولد الأسئلة بالذكاء الاصطناعي" class="logo">


<div class="input-group">
    <label for="text-input">الصق نصًا هنا:</label>
    <textarea id="text-input" placeholder="مثال: الذكاء الاصطناعي هو فرع من علوم الحاسوب..."></textarea>
</div>
<div class="or-divider">أو</div>
<div class="input-group">
    <div class="file-input-container">
        <input type="file" id="file-input" accept=".txt">
        <span class="file-input-label"><span></span> اضغط هنا لرفع الملف</span>
    </div>
</div>
<button class="btn" id="generate"> توليد الأسئلة</button>
<div id="questions"></div>
</div>
<script>
const textarea = document.getElementById('text-input');
const fileInput = document.getElementById('file-input');
const fileLabel = document.querySelector('.file-input-label');
const historyBtn = document.getElementById('history-btn');
const historyPanel = document.getElementById('history-panel');
const newChatBtn = document.getElementById('new-chat-btn');
let history = [];

fileInput.addEventListener('change', function(event){
    const file = event.target.files[0];
    if(file){
        fileLabel.innerHTML = `<span>📄</span> ${file.name}`;
        const reader = new FileReader();
        reader.onload = function(e){ 
            textarea.value=e.target.result; 
            textarea.style.height='auto'; 
            textarea.style.height=textarea.scrollHeight+'px'; 
        };
        reader.readAsText(file,"UTF-8");
    } else { 
        fileLabel.innerHTML=`<span></span> اضغط هنا لرفع الملف`; 
    }
});

textarea.addEventListener('input', function(){ 
    this.style.height='auto'; 
    this.style.height=this.scrollHeight+'px'; 
});

async function generateQuestions(text){
    const questionsDiv = document.getElementById('questions');
    questionsDiv.innerHTML = "<p>⏳ جاري التوليد...</p>"; // إظهار حالة التحميل

    try{ const response = await fetch("/generate",{
            method:"POST",
            headers:{"Content-Type":"application/json"},
            body:JSON.stringify({text})
        });
        const data = await response.json();

        if(data.questions){
            let qaPairs = data.questions.map((q,i)=>`<li><b>سؤال ${i+1}:</b> ${q}</li>`);
            questionsDiv.innerHTML=`<h3>الأسئلة:</h3><ul>${qaPairs.join('')}</ul>`;
        }else{
            questionsDiv.innerHTML = `<p>❌ لم يتم التوليد.</p>`;
        }
    }catch(error){
        questionsDiv.innerHTML = `<p>⚠️ حدث خطأ أثناء الاتصال بالخادم.</p>`;
        console.error(error);
    }
}

document.getElementById('generate').addEventListener('click', ()=>{
    const text = textarea.value.trim();
    const questionsDiv = document.getElementById('questions');
    if(text){
        questionsDiv.innerHTML = "<p>⏳ جاري التوليد...</p>"; // يظهر مباشرة عند الضغط
        generateQuestions(text);
    } else {
        questionsDiv.innerHTML = "<p>⚠️ الرجاء إدخال نص أو رفع ملف.</p>";
    }
});
</script>

</body>
</html>"""
# --- Routes
@app.route("/")
def index():
    return render_template_string(HTML_PAGE)

@app.route("/generate", methods=["POST"])
def generate():
    data = request.json
    text = data.get("text","").strip()
    if not text: 
        return jsonify({"error":"النص فارغ"}),400
    
    # تحديد العدد المناسب تلقائيًا
    num_words = len(text.split())
    if num_words < 50:
        max_questions = 5
    elif num_words < 150:
        max_questions = 10
    else:
        max_questions = 20

    questions = generate_questions(text, max_questions)
    return jsonify({"questions": questions})

if __name__=="__main__":
    app.run(debug=True)