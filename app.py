import os
from flask import Flask, render_template, request, send_file
import pdfplumber
import docx
from werkzeug.utils import secure_filename
from fpdf import FPDF
from langchain_groq import ChatGroq
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

# Flask app setup
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['RESULTS_FOLDER'] = 'results/'
app.config['ALLOWED_EXTENSIONS'] = {'pdf', 'txt', 'docx'}

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# Initialize LangChain LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="openai/gpt-oss-120b",  # Updated model name
    temperature=0.0
)

# LangChain prompt template
mcq_prompt = PromptTemplate(
    input_variables=["context", "num_questions"],
    template="""
You are an AI assistant helping the user generate multiple-choice questions (MCQs) from the text below.

IMPORTANT: You MUST detect the language of the input text and generate ALL questions, answer options, and labels in that SAME language. For example, if the text is in Vietnamese, the entire output must be in Vietnamese. If the text is in English, the entire output must be in English. Do NOT translate or switch to any other language.

Text:
{context}

Generate {num_questions} MCQs. Each should include:
- A clear question (in the same language as the input text)
- Four answer options labeled A, B, C, and D (in the same language as the input text)
- The correct answer clearly indicated at the end

Format:
## Câu hỏi (or Question in English documents) [number question]: [question text]
A. [option A]
B. [option B]
C. [option C]
D. [option D]
Đáp án đúng (or Correct Answer in English documents): [correct option]
Dont change anything in the format. Follow it strictly.
"""
)

mcq_chain = LLMChain(llm=llm, prompt=mcq_prompt)

# File validation
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Text extraction
def extract_text_from_file(file_path):
    ext = file_path.rsplit('.', 1)[1].lower()
    if ext == 'pdf':
        with pdfplumber.open(file_path) as pdf:
            return ''.join([page.extract_text() for page in pdf.pages if page.extract_text()])
    elif ext == 'docx':
        doc = docx.Document(file_path)
        return ' '.join([para.text for para in doc.paragraphs])
    elif ext == 'txt':
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    return None

# MCQ generation
def generate_mcqs_with_langchain(text, num_questions):
    response = mcq_chain.run({"context": text, "num_questions": num_questions})
    return response.strip()

# Save MCQs to text file
def save_mcqs_to_file(mcqs, filename):
    path = os.path.join(app.config['RESULTS_FOLDER'], filename)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(mcqs)
    return path

# Save MCQs to PDF
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')

def create_pdf(mcqs, filename):
    pdf = FPDF()
    pdf.add_page()

    # Use Unicode TTF font to support Vietnamese and other languages
    font_path = os.path.join(FONT_DIR, 'arial.ttf')
    pdf.add_font('ArialUni', '', font_path)
    pdf.set_font('ArialUni', size=12)

    for mcq in mcqs.split("##"):
        if mcq.strip():
            pdf.multi_cell(0, 10, mcq.strip())
            pdf.ln(5)

    path = os.path.join(app.config['RESULTS_FOLDER'], filename)
    pdf.output(path)
    return path

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate_mcqs():
    if 'file' not in request.files:
        return "No file uploaded."

    file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        text = extract_text_from_file(file_path)
        if text:
            num_questions = int(request.form['num_questions'])
            mcqs = generate_mcqs_with_langchain(text, num_questions)

            # Save output
            base_name = filename.rsplit('.', 1)[0]
            txt_file = f"generated_mcqs_{base_name}.txt"
            pdf_file = f"generated_mcqs_{base_name}.pdf"
            save_mcqs_to_file(mcqs, txt_file)
            create_pdf(mcqs, pdf_file)

            return render_template('results.html', mcqs=mcqs, txt_filename=txt_file, pdf_filename=pdf_file)

    return "Invalid file format or upload error."

@app.route('/history')
def history():
    results_folder = app.config['RESULTS_FOLDER']
    files = []
    for f in sorted(os.listdir(results_folder), reverse=True):
        if f.endswith('.txt'):
            base = f[len('generated_mcqs_'):-len('.txt')]
            pdf_name = f.replace('.txt', '.pdf')
            has_pdf = os.path.exists(os.path.join(results_folder, pdf_name))
            files.append({
                'name': base.replace('_', ' '),
                'txt': f,
                'pdf': pdf_name if has_pdf else None
            })
    return render_template('history.html', files=files)

@app.route('/view/<filename>')
def view_file(filename):
    if not filename.endswith('.txt'):
        return "Không hỗ trợ xem file này.", 400
    path = os.path.join(app.config['RESULTS_FOLDER'], filename)
    if not os.path.exists(path):
        return "File không tồn tại.", 404
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    base = filename[len('generated_mcqs_'):-len('.txt')]
    name = base.replace('_', ' ')
    pdf_name = filename.replace('.txt', '.pdf')
    has_pdf = os.path.exists(os.path.join(app.config['RESULTS_FOLDER'], pdf_name))
    return render_template('view.html', content=content, name=name, txt_filename=filename, pdf_filename=pdf_name if has_pdf else None)

@app.route('/download/<filename>')
def download_file(filename):
    path = os.path.join(app.config['RESULTS_FOLDER'], filename)
    return send_file(path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
