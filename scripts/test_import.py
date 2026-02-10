import os
import sys

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

try:
    from google import genai
    print("Successfully imported google.genai (google-genai)")
except ImportError as e:
    print(f"Failed to import google-genai: {e}")

try:
    from deepFinder.core.schemas import AggregatedContext, TaskInput
    print("Successfully imported deepFinder.core.schemas")
except ImportError as e:
    print(f"Failed to import deepFinder.core.schemas: {e}")

try:
    from deepFinder.steps.base import BaseStep
    print("Successfully imported deepFinder.steps.base")
except ImportError as e:
    print(f"Failed to import deepFinder.steps.base: {e}")

try:
    from deepFinder.steps.reverse_image_search import ReverseImageSearch
    print("Successfully imported deepFinder.steps.reverse_image_search")
except ImportError as e:
    print(f"Failed to import deepFinder.steps.reverse_image_search: {e}")

try:
    from deepFinder.steps.synthid_detection import SynthIDDetection
    print("Successfully imported deepFinder.steps.synthid_detection")
except ImportError as e:
    print(f"Failed to import deepFinder.steps.synthid_detection: {e}")

try:
    from deepFinder.steps.visual_forensics import VisualForensicsAgent
    print("Successfully imported deepFinder.steps.visual_forensics")
except ImportError as e:
    print(f"Failed to import deepFinder.steps.visual_forensics: {e}")

try:
    from deepFinder.steps.judge_system import JudgeSystem
    print("Successfully imported deepFinder.steps.judge_system")
except ImportError as e:
    print(f"Failed to import deepFinder.steps.judge_system: {e}")

try:
    from deepFinder.steps.ai_metadata_analyzer import AIMetadataAnalyzer
    print("Successfully imported deepFinder.steps.ai_metadata_analyzer")
except ImportError as e:
    print(f"Failed to import deepFinder.steps.ai_metadata_analyzer: {e}")
