__all__ = [
	"AIMetadataAnalyzer",
	"JudgeSystem",
	"ReverseImageSearch",
	"SynthIDDetection",
	"VisualForensicsAgent",
]


def __getattr__(name: str):
	if name == "AIMetadataAnalyzer":
		from .ai_metadata_analyzer import AIMetadataAnalyzer

		return AIMetadataAnalyzer
	if name == "JudgeSystem":
		from .judge_system import JudgeSystem

		return JudgeSystem
	if name == "ReverseImageSearch":
		from .reverse_image_search import ReverseImageSearch

		return ReverseImageSearch
	if name == "SynthIDDetection":
		from .synthid_detection import SynthIDDetection

		return SynthIDDetection
	if name == "VisualForensicsAgent":
		from .visual_forensics import VisualForensicsAgent

		return VisualForensicsAgent
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


