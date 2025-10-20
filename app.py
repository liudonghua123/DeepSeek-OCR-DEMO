import gradio as gr
import torch
from transformers import AutoModel, AutoTokenizer
import spaces
import os
import tempfile
from PIL import Image, ImageDraw
import re # Import thư viện regular expression

# --- 1. Load Model and Tokenizer (Done only once at startup) ---
print("Loading model and tokenizer...")
model_name = "deepseek-ai/DeepSeek-OCR"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# Load the model to CPU first; it will be moved to GPU during processing
model = AutoModel.from_pretrained(
    model_name,
    _attn_implementation="flash_attention_2",
    trust_remote_code=True,
    use_safetensors=True,
)
model = model.eval()
print("✅ Model loaded successfully.")

# --- Helper function to find pre-generated result images ---
def find_result_image(path):
    for filename in os.listdir(path):
        if "grounding" in filename or "result" in filename:
            try:
                image_path = os.path.join(path, filename)
                return Image.open(image_path)
            except Exception as e:
                print(f"Error opening result image {filename}: {e}")
    return None

# --- 2. Main Processing Function (UPDATED) ---
@spaces.GPU
def process_ocr_task(image, model_size, task_type, ref_text):
    """
    Processes an image with DeepSeek-OCR for all supported tasks.
    """
    if image is None:
        return "Please upload an image first.", None

    print("🚀 Moving model to GPU...")
    model_gpu = model.cuda().to(torch.bfloat16)
    print("✅ Model is on GPU.")

    with tempfile.TemporaryDirectory() as output_path:
        # Build the prompt... (same as before)
        if task_type == "📝 Free OCR":
            prompt = "<image>\nFree OCR."
        elif task_type == "📄 Convert to Markdown":
            prompt = "<image>\n<|grounding|>Convert the document to markdown."
        elif task_type == "📈 Parse Figure":
            prompt = "<image>\nParse the figure."
        elif task_type == "🔍 Locate Object by Reference":
            if not ref_text or ref_text.strip() == "":
                raise gr.Error("For the 'Locate' task, you must provide the reference text to find!")
            prompt = f"<image>\nLocate <|ref|>{ref_text.strip()}<|/ref|> in the image."
        else:
            prompt = "<image>\nFree OCR."

        temp_image_path = os.path.join(output_path, "temp_image.png")
        image.save(temp_image_path)

        # Configure model size... (same as before)
        size_configs = {
            "Tiny": {"base_size": 512, "image_size": 512, "crop_mode": False},
            "Small": {"base_size": 640, "image_size": 640, "crop_mode": False},
            "Base": {"base_size": 1024, "image_size": 1024, "crop_mode": False},
            "Large": {"base_size": 1280, "image_size": 1280, "crop_mode": False},
            "Gundam (Recommended)": {"base_size": 1024, "image_size": 640, "crop_mode": True},
        }
        config = size_configs.get(model_size, size_configs["Gundam (Recommended)"])

        print(f"🏃 Running inference with prompt: {prompt}")
        text_result = model_gpu.infer(
            tokenizer,
            prompt=prompt,
            image_file=temp_image_path,
            output_path=output_path,
            base_size=config["base_size"],
            image_size=config["image_size"],
            crop_mode=config["crop_mode"],
            save_results=True,
            test_compress=True,
            eval_mode=True,
        )

        print(f"====\n📄 Text Result: {text_result}\n====")

        # --- NEW: Handle the output with custom bounding box drawing ---
        result_image_pil = None
        
        if task_type == "🔍 Locate Object by Reference":
            # Define the pattern to find coordinates like [[280, 15, 696, 997]]
            pattern = re.compile(r"<\|det\|>\[\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\]<\|/det\|>")
            match = pattern.search(text_result)

            if match:
                print("✅ Found bounding box coordinates. Drawing on the original image.")
                # Extract coordinates as integers
                coords_norm = [int(c) for c in match.groups()]
                x1_norm, y1_norm, x2_norm, y2_norm = coords_norm
                
                # Get the original image's dimensions
                w, h = image.size
                
                # Scale the normalized coordinates (from 1000x1000 space) to the image's actual size
                x1 = int(x1_norm / 1000 * w)
                y1 = int(y1_norm / 1000 * h)
                x2 = int(x2_norm / 1000 * w)
                y2 = int(y2_norm / 1000 * h)
                
                # Create a copy of the original image to draw on
                image_with_bbox = image.copy()
                draw = ImageDraw.Draw(image_with_bbox)
                
                # Draw the rectangle with a red outline, 3 pixels wide
                draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                
                result_image_pil = image_with_bbox
            else:
                print("⚠️ Could not parse bbox from text. Falling back to searching for a result image.")
                result_image_pil = find_result_image(output_path)
        else:
            # For other tasks, use the old method of finding the generated image
            result_image_pil = find_result_image(output_path)
            
        return text_result, result_image_pil


# --- 3. Build the Gradio Interface ---
with gr.Blocks(title="🐳DeepSeek-OCR🐳", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🐳 Full Demo of DeepSeek-OCR 🐳
        Upload an image to explore the document recognition and understanding capabilities of DeepSeek-OCR.
        
        **💡 How to use:**
        1.  **Upload an image** using the upload box.
        2.  Select a **Model Size**. `Gundam` is recommended for most documents for a good balance of speed and accuracy.
        3.  Choose a **Task Type**:
            - **📝 Free OCR**: Extracts raw text from the image. Best for simple text extraction.
            - **📄 Convert to Markdown**: Converts the entire document into Markdown format, preserving structure like headers, lists, and tables.
            - **📈 Parse Figure**: Analyzes and extracts structured data from charts, graphs, and geometric figures.
            - **🔍 Locate Object by Reference**: Finds a specific object or piece of text in the image. You **must** type what you're looking for into the **"Reference Text"** box that appears.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="🖼️ Upload Image", sources=["upload", "clipboard"])

            model_size = gr.Dropdown(
                choices=["Tiny", "Small", "Base", "Large", "Gundam (Recommended)"],
                value="Gundam (Recommended)",
                label="⚙️ Model Size",
            )

            task_type = gr.Dropdown(
                choices=["📝 Free OCR", "📄 Convert to Markdown", "📈 Parse Figure", "🔍 Locate Object by Reference"],
                value="📄 Convert to Markdown",
                label="🚀 Task Type",
            )
            
            ref_text_input = gr.Textbox(
                label="📝 Reference Text (for Locate task)",
                placeholder="e.g., the teacher, 11-2=, a red car...",
                visible=False, # Initially hidden
            )

            submit_btn = gr.Button("Process Image", variant="primary")

        with gr.Column(scale=2):
            output_text = gr.Textbox(label="📄 Text Result", lines=15, show_copy_button=True)
            output_image = gr.Image(label="🖼️ Image Result (if any)", type="pil")

    # --- UI Interaction Logic ---
    def toggle_ref_text_visibility(task):
        # If the user selects the 'Locate' task, make the reference textbox visible
        if task == "🔍 Locate Object by Reference":
            return gr.Textbox(visible=True)
        else:
            return gr.Textbox(visible=False)

    # When the 'task_type' dropdown changes, call the function to update the visibility
    task_type.change(
        fn=toggle_ref_text_visibility,
        inputs=task_type,
        outputs=ref_text_input,
    )
    
    # Define what happens when the submit button is clicked
    submit_btn.click(
        fn=process_ocr_task,
        inputs=[image_input, model_size, task_type, ref_text_input],
        outputs=[output_text, output_image],
    )

    # --- Example Images and Tasks ---
    gr.Examples(
        examples=[
            ["doc_markdown.png", "Gundam (Recommended)", "📄 Convert to Markdown", ""],
            ["chart.png", "Gundam (Recommended)", "📈 Parse Figure", ""],
            ["teacher.jpg", "Base", "🔍 Locate Object by Reference", "the teacher"],
            ["math_locate.jpg", "Small", "🔍 Locate Object by Reference", "20-10"],
            ["receipt.jpg", "Base", "📝 Free OCR", ""],
        ],
        inputs=[image_input, model_size, task_type, ref_text_input],
        outputs=[output_text, output_image],
        fn=process_ocr_task,
        cache_examples=False, # Disable caching to ensure examples run every time
    )

# --- 4. Launch the App ---
if __name__ == "__main__":
    # Create an 'examples' directory if it doesn't exist
    if not os.path.exists("examples"):
        os.makedirs("examples")
    # Please manually download the example images into the "examples" folder.
    # e.g., doc_markdown.png, chart.png, teacher.png, math_locate.png, receipt.jpg
    
    demo.queue(max_size=20)
    demo.launch(share=True) # Set share=True to create a public link