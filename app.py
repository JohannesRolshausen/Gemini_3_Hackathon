import json
import os
import queue
import sys
import threading

from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src")


def resource_path(relative_path: str) -> str:
    """Return an absolute path to a resource in dev or PyInstaller onefile mode.

    PyInstaller extracts bundled files under `sys._MEIPASS` at runtime.
    In dev, resources live in this repo (typically under `src/deepFinder`).
    """

    base_path = getattr(sys, "_MEIPASS", _REPO_ROOT)

    # 1) If we bundle resources to the app root (recommended)
    candidate = os.path.join(base_path, relative_path)
    if os.path.exists(candidate):
        return candidate

    # 2) Dev layout: resources under src/deepFinder/<relative>
    candidate = os.path.join(base_path, "src", "deepFinder", relative_path)
    if os.path.exists(candidate):
        return candidate

    # 3) Alternative bundled layout: deepFinder/<relative>
    candidate = os.path.join(base_path, "deepFinder", relative_path)
    if os.path.exists(candidate):
        return candidate

    # Fall back to the first candidate even if it doesn't exist.
    return os.path.join(base_path, relative_path)


def _ensure_src_on_syspath_for_dev() -> None:
    """Make `src/` importable in dev; PyInstaller doesn't need this."""

    if _SRC_ROOT not in sys.path and os.path.isdir(_SRC_ROOT):
        sys.path.insert(0, _SRC_ROOT)


try:
    from deepFinder.pipeline_service import run_pipeline_with_progress_events
    from deepFinder.core.env_prompts import ensure_env_vars_present
except ModuleNotFoundError:
    _ensure_src_on_syspath_for_dev()
    from deepFinder.pipeline_service import run_pipeline_with_progress_events
    from deepFinder.core.env_prompts import ensure_env_vars_present

app = Flask(
    __name__,
    template_folder=resource_path("templates"),
    static_folder=resource_path("static"),
)
CORS(app)

# Global queue for progress updates
progress_queue = queue.Queue()


def send_progress_update(event_type: str, data: dict) -> None:
    """Send a progress update to the frontend."""
    progress_queue.put({"type": event_type, "data": data})


def run_pipeline(image_path: str, user_text: str = "") -> None:
    """Run the deepfake detection pipeline (delegates logic to pipeline_service)."""
    run_pipeline_with_progress_events(
        image_path=image_path,
        user_text=user_text,
        send_event=send_progress_update,
    )

@app.route('/')
def index():
    """Serve the frontend"""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    """Start the analysis pipeline"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    user_text = request.form.get('text', '')
    
    if file.filename == '':
        return jsonify({'error': 'No image file selected'}), 400
    
    # Save uploaded file temporarily
    upload_dir = 'uploads'
    os.makedirs(upload_dir, exist_ok=True)
    
    filepath = os.path.join(upload_dir, file.filename)
    file.save(filepath)
    
    # Clear the progress queue
    while not progress_queue.empty():
        try:
            progress_queue.get_nowait()
        except queue.Empty:
            break
    
    # Start pipeline in background thread
    thread = threading.Thread(target=run_pipeline, args=(filepath, user_text))
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'status': 'started',
        'message': 'Analysis started'
    })

@app.route('/api/progress')
def progress():
    """Server-Sent Events endpoint for real-time progress updates"""
    def generate():
        while True:
            try:
                # Wait for progress update (with timeout)
                update = progress_queue.get(timeout=1)
                yield f"data: {json.dumps(update)}\n\n"
            except queue.Empty:
                # Send heartbeat to keep connection alive
                yield ": heartbeat\n\n"
    
    return Response(generate(), mimetype='text/event-stream')

@app.route('/api/upload-local', methods=['POST'])
def upload_local():
    """Handle local file path upload"""
    data = request.json
    image_path = data.get('image_path')
    user_text = data.get('text', '')
    
    if not image_path or not os.path.exists(image_path):
        return jsonify({'error': 'Invalid image path'}), 400
    
    # Clear the progress queue
    while not progress_queue.empty():
        try:
            progress_queue.get_nowait()
        except queue.Empty:
            break
    
    # Start pipeline in background thread
    thread = threading.Thread(target=run_pipeline, args=(image_path, user_text))
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'status': 'started',
        'message': 'Analysis started'
    })

if __name__ == '__main__':
    ensure_env_vars_present(
        ["GEMINI_API_KEY", "CLOUD_VISION_API_KEY"]
    )
    os.makedirs('uploads', exist_ok=True)
    app.run(debug=True, port=5000, threaded=True)

