## How to run it

### Quick Way 

Run the app "deepfinder" (or deepfinder.exe on Windows) inside of /dist and put in the required keys in your CLI when prompted.

### Manual Way

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the Flask server:

```bash
python app.py
```

3. Type in the required keys in your CLI when prompted 


3. Open your browser and navigate to:

```bash
http://localhost:5000
```

4. Upload an image and optionally provide context text, then click "Analyze Image"


### Command Line Interface only

```bash
python main.py --img "PATH_TO_IMG" --text "USER_TEXT"
```

## For local development only

### How to run the automated tests
python -m pytest -s

### Putting the API KEYs into the environment

1. add your api key to an .env file in root that is only on your local machine. It should look like this:

```bash
GEMINI_API_KEY=your_api_key_here
CLOUD_VISION_API_KEY=your_api_key_here
```

### Building the Project

Install pyinstaller via:
```bash
pip install pyinstaller
```

Next run the following command to build the project:
Windows: 
```bash
pyinstaller --noconfirm --onefile --console --name "deepfinder" --paths "src" --add-data "src\deepFinder\templates;templates" --add-data "src\deepFinder\static;static" app.py
```
Linux:
```bash
pyinstaller --noconfirm --onefile --console --name "deepfinder" --paths "src" --add-data "src/deepFinder/templates:templates" --add-data "src/deepFinder/static:static" app.py
```
