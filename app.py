from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
import os
import subprocess
import threading
from datetime import datetime
from pathlib import Path
import mimetypes
import time

app = Flask(__name__, static_folder='static')
CORS(app)  # Enable CORS for all routes

# ============= CONFIGURE YOUR PATHS HERE =============
BASE_DIRECTORY = r"C:\KidneyTumor_EnhancedProject\outputs\xai_reports"
PROJECT_ROOT = r"C:\KidneyTumor_EnhancedProject"  # Where to run the python command
PYTHON_PATH = r"C:\KidneyTumor_EnhancedProject\.venv\Scripts\python.exe"  # Python from virtual environment
K_VALUE = 20  # Default k value for visualization
# ====================================================

# Store running processes
running_processes = {}

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/base-path', methods=['GET'])
def get_base_path():
    """Return the configured base directory"""
    return jsonify({'basePath': BASE_DIRECTORY})

@app.route('/api/generate', methods=['POST'])
def generate_visualization():
    """Run the visualization command for a given case"""
    try:
        data = request.get_json()
        print(f"[DEBUG] Received data: {data}")
    except Exception as e:
        print(f"[ERROR] Failed to parse JSON: {e}")
        return jsonify({'error': 'Invalid JSON data'}), 400
    
    case_input = data.get('caseNumber', '').strip()
    k_value = data.get('k', K_VALUE)
    
    print(f"[DEBUG] Case input: {case_input}, K value: {k_value}")
    
    if not case_input:
        return jsonify({'error': 'Case number is required'}), 400
    
    # Extract case number (handle both "xai_case_00020" and "case_00020" and "00020")
    if case_input.startswith('xai_'):
        case_number = case_input.replace('xai_', '')
    elif not case_input.startswith('case_'):
        case_number = f'case_{case_input}'
    else:
        case_number = case_input
    
    xai_folder_name = f'xai_{case_number}'
    
    print(f"[INFO] Generating visualization for {case_number} with k={k_value}")
    
    try:
        # Build the command using the virtual environment Python
        cmd = [
            PYTHON_PATH, '-m', 'xai.visualize_results',
            '--case', case_number,
            '--k', str(k_value)
        ]
        
        print(f"[INFO] Running command: {' '.join(cmd)}")
        print(f"[INFO] Working directory: {PROJECT_ROOT}")
        
        # Run the command
        process = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        
        # Store process info
        process_id = f"{case_number}_{int(time.time())}"
        running_processes[process_id] = {
            'process': process,
            'case': case_number,
            'folder': xai_folder_name
        }
        
        # Wait for process to complete (with timeout)
        stdout, stderr = process.communicate(timeout=300)  # 5 minute timeout
        
        if process.returncode == 0:
            print(f"[SUCCESS] Visualization generated successfully")
            print(f"[OUTPUT] {stdout}")
            
            # Check if output folder exists
            output_path = os.path.join(BASE_DIRECTORY, xai_folder_name)
            if os.path.exists(output_path):
                return jsonify({
                    'success': True,
                    'message': f'Visualization generated successfully for {case_number}',
                    'folderName': xai_folder_name,
                    'output': stdout
                })
            else:
                return jsonify({
                    'success': False,
                    'error': f'Command completed but output folder not found: {output_path}',
                    'output': stdout,
                    'stderr': stderr
                }), 500
        else:
            print(f"[ERROR] Command failed with return code {process.returncode}")
            print(f"[STDERR] {stderr}")
            return jsonify({
                'success': False,
                'error': f'Visualization command failed',
                'output': stdout,
                'stderr': stderr
            }), 500
            
    except subprocess.TimeoutExpired:
        process.kill()
        return jsonify({
            'success': False,
            'error': 'Visualization command timed out (exceeded 5 minutes)'
        }), 500
    except Exception as e:
        print(f"[ERROR] Exception: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Error running visualization: {str(e)}'
        }), 500

@app.route('/api/folder', methods=['POST'])
def get_folder():
    data = request.get_json()
    folder_name = data.get('folderPath', '').strip()
    
    if not folder_name:
        return jsonify({'error': 'Folder name is required'}), 400
    
    # Construct full path from base directory + folder name
    full_path = os.path.join(BASE_DIRECTORY, folder_name)
    absolute_path = os.path.abspath(full_path)
    
    # Security check: ensure the path is within BASE_DIRECTORY
    if not absolute_path.startswith(os.path.abspath(BASE_DIRECTORY)):
        return jsonify({'error': 'Access denied: Path outside base directory'}), 403
    
    # Check if path exists
    if not os.path.exists(absolute_path):
        return jsonify({'error': f'Folder "{folder_name}" not found in base directory'}), 404
    
    # Check if it's a directory
    if not os.path.isdir(absolute_path):
        return jsonify({'error': 'Path is not a directory'}), 400
    
    try:
        # Read directory contents
        items = []
        for item_name in os.listdir(absolute_path):
            item_path = os.path.join(absolute_path, item_name)
            
            try:
                stats = os.stat(item_path)
                is_dir = os.path.isdir(item_path)
                
                # Get file extension for icon display
                file_ext = os.path.splitext(item_name)[1].lower() if not is_dir else None
                
                items.append({
                    'name': item_name,
                    'type': 'folder' if is_dir else 'file',
                    'extension': file_ext,
                    'size': None if is_dir else stats.st_size,
                    'modified': datetime.fromtimestamp(stats.st_mtime).isoformat(),
                    'relativePath': os.path.join(folder_name, item_name).replace('\\', '/')
                })
            except (PermissionError, OSError):
                continue
        
        return jsonify({
            'path': absolute_path,
            'relativePath': folder_name,
            'items': items
        })
    
    except PermissionError:
        return jsonify({'error': 'Permission denied to read this folder'}), 403
    except Exception as e:
        return jsonify({'error': f'Error reading folder: {str(e)}'}), 500

@app.route('/api/file', methods=['POST'])
def serve_file():
    """Serve individual files for viewing"""
    data = request.get_json()
    file_path = data.get('filePath', '')
    
    # Normalize path separators
    file_path = file_path.replace('/', os.sep).replace('\\', os.sep)
    
    print(f"[DEBUG] Requested file path: {file_path}")
    print(f"[DEBUG] Base directory: {BASE_DIRECTORY}")
    
    full_path = os.path.join(BASE_DIRECTORY, file_path)
    absolute_path = os.path.abspath(full_path)
    
    print(f"[DEBUG] Full path: {full_path}")
    print(f"[DEBUG] Absolute path: {absolute_path}")
    print(f"[DEBUG] File exists: {os.path.exists(absolute_path)}")
    
    # Security check
    base_abs = os.path.abspath(BASE_DIRECTORY)
    if not absolute_path.startswith(base_abs):
        print(f"[DEBUG] Security check failed")
        return jsonify({'error': 'Access denied'}), 403
    
    if not os.path.exists(absolute_path):
        print(f"[DEBUG] File does not exist")
        return jsonify({'error': f'File not found at: {absolute_path}'}), 404
    
    if os.path.isdir(absolute_path):
        return jsonify({'error': 'Cannot serve directories'}), 400
    
    try:
        # Determine mimetype
        mimetype, _ = mimetypes.guess_type(absolute_path)
        
        # For images and other binary files, return as base64
        _, ext = os.path.splitext(absolute_path)
        ext = ext.lower()
        
        if ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp']:
            import base64
            with open(absolute_path, 'rb') as f:
                encoded = base64.b64encode(f.read()).decode('utf-8')
            return jsonify({
                'type': 'image',
                'data': f'data:{mimetype};base64,{encoded}',
                'mimetype': mimetype
            })
        elif ext == '.json':
            with open(absolute_path, 'r', encoding='utf-8') as f:
                return jsonify({
                    'type': 'json',
                    'data': f.read()
                })
        elif ext in ['.txt', '.log', '.md', '.csv']:
            with open(absolute_path, 'r', encoding='utf-8') as f:
                return jsonify({
                    'type': 'text',
                    'data': f.read()
                })
        else:
            return send_file(absolute_path, mimetype=mimetype)
            
    except Exception as e:
        return jsonify({'error': f'Error serving file: {str(e)}'}), 500

if __name__ == '__main__':
    print('=' * 70)
    print('🚀 XAI Folder Browser & Visualization Server')
    print('=' * 70)
    print(f'📂 Base Directory: {BASE_DIRECTORY}')
    print(f'🔬 Project Root: {PROJECT_ROOT}')
    print(f'🐍 Python Path: {PYTHON_PATH}')
    print(f'🌐 Server URL: http://localhost:5000')
    print('=' * 70)
    print('✨ Enter case number to generate visualization and view results')
    print('🖱️  Double-click files to view them!')
    print('⏹️  Press Ctrl+C to stop the server')
    print('=' * 70)
    app.run(debug=True, port=5000, threaded=True)