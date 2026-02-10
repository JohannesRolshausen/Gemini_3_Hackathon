import json
import re
from typing import Dict, List

from ..core.llm import query_llm
from ..core.schemas import StepResult, TaskInput
from .base import BaseStep


class JudgeSystem(BaseStep):
    def run(self, input_data: TaskInput) -> StepResult:
        print(f"⚖️ Starting Judge System Debate for: {input_data.image_path}")
        
        try:
            from PIL import Image

            img = Image.open(input_data.image_path)
        except Exception as e:
            print(f"⚠️ Could not load image at {input_data.image_path}: {e}")
            img = None

        max_rounds = 3
        debate_history: List[Dict[str, str]] = []
        
        final_judgment = None
        rounds_completed = 0
        
        for round_num in range(1, max_rounds + 1):
            print(f"\n--- Debate Round {round_num} ---")
            
            # 1. Debate Agents
            # Pro-Fake Agent
            pro_fake_prompt = self._create_agent_prompt(
                role="Pro-Fake",
                input_data=input_data,
                history=debate_history,
                round_num=round_num
            )
            fake_argument = query_llm(pro_fake_prompt, images=[img] if img else None)
            
            # Check if query_llm returned an error
            if fake_argument and fake_argument.startswith('Error'):
                raise Exception(f"Failed to get Pro-Fake argument: {fake_argument}")
            
            print(f"😈 Pro-Fake: {fake_argument[:100]}...")
            
            # Pro-Real Agent
            pro_real_prompt = self._create_agent_prompt(
                role="Pro-Real",
                input_data=input_data,
                history=debate_history,
                round_num=round_num
            )
            real_argument = query_llm(pro_real_prompt, images=[img] if img else None)
            
            # Check if query_llm returned an error
            if real_argument and real_argument.startswith('Error'):
                raise Exception(f"Failed to get Pro-Real argument: {real_argument}")
            
            print(f"😇 Pro-Real: {real_argument[:100]}...")
            
            # Update History
            debate_history.append({
                "round": round_num,
                "pro_fake": fake_argument,
                "pro_real": real_argument
            })
            
            # 2. Judge Agent
            judge_prompt = self._create_judge_prompt(
                input_data=input_data,
                history=debate_history,
                round_num=round_num,
                max_rounds=max_rounds
            )
            
            judge_response = query_llm(judge_prompt, images=[img] if img else None)
            
            # Check if query_llm returned an error
            if judge_response and judge_response.startswith('Error'):
                raise Exception(f"Failed to get Judge response: {judge_response}")
            
            try:
                # Expecting JSON from Judge
                # Clean up potential markdown code blocks
                cleaned_response = judge_response.replace("```json", "").replace("```", "").strip()
                judge_decision = json.loads(cleaned_response)
                
                decision = judge_decision.get("decision")
                reasoning = judge_decision.get("reasoning")
                reasoning_text = "" if reasoning is None else str(reasoning)
                print(f"👨‍⚖️ Judge: {decision} - {reasoning_text[:100]}...")
                
                if decision == "TERMINATE" or round_num == max_rounds:
                    final_judgment = judge_decision
                    rounds_completed = round_num
                    break
                    
            except json.JSONDecodeError:
                print(f"⚠️ Judge returned invalid JSON: {judge_response}")
                
                # Try to extract JSON from mixed text response
                judge_decision = None
                try:
                    # Look for JSON object in the response
                    # Try to find a JSON object (more flexible pattern)
                    json_match = re.search(r'\{[^{}]*(?:"decision"|"final_verdict"|"explanation")[^{}]*\}', judge_response, re.DOTALL)
                    if json_match:
                        try:
                            judge_decision = json.loads(json_match.group())
                            print(f"✅ Extracted JSON from mixed response")
                        except json.JSONDecodeError:
                            # Try to find the largest JSON object
                            start_idx = judge_response.find('{')
                            end_idx = judge_response.rfind('}')
                            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                                json_str = judge_response[start_idx:end_idx+1]
                                try:
                                    judge_decision = json.loads(json_str)
                                    print(f"✅ Extracted JSON from response boundaries")
                                except json.JSONDecodeError:
                                    pass
                except Exception as e:
                    print(f"⚠️ Failed to extract JSON: {e}")
                
                # If we successfully extracted JSON, use it
                if judge_decision:
                    decision = judge_decision.get("decision")
                    reasoning = judge_decision.get("reasoning")
                    reasoning_text = "" if reasoning is None else str(reasoning)
                    print(f"👨‍⚖️ Judge: {decision} - {reasoning_text[:100] if reasoning_text else 'N/A'}...")
                    
                    if decision == "TERMINATE" or round_num == max_rounds:
                        final_judgment = judge_decision
                        rounds_completed = round_num
                        break
                
                # If we're on the final round and still no valid JSON, try to extract info from text
                if round_num == max_rounds and not final_judgment:
                    # Check if the response contains an error (like 429)
                    if '429' in judge_response or '503' in judge_response or 'Error' in judge_response:
                        raise Exception(f"Judge API error: {judge_response}")
                    
                    # Try to extract verdict and explanation from plain text
                    verdict = "Inconclusive"
                    explanation = "Judge failed to return valid JSON."
                    
                    # Look for verdict keywords
                    if 'inconclusive' in judge_response.lower():
                        verdict = "Inconclusive"
                    elif 'fake' in judge_response.lower() and 'real' not in judge_response.lower():
                        verdict = "Fake"
                    elif 'real' in judge_response.lower() and 'fake' not in judge_response.lower():
                        verdict = "Real"
                    
                    # Try to extract explanation (text after "TERMINATE" or verdict)
                    lines = judge_response.split('\n')
                    explanation_parts = []
                    found_terminate = False
                    for line in lines:
                        line = line.strip()
                        if not line or line in ['TERMINATE', 'Inconclusive', 'Fake', 'Real']:
                            if line in ['TERMINATE', 'Inconclusive', 'Fake', 'Real']:
                                found_terminate = True
                            continue
                        # Skip JSON-like lines
                        if line.startswith('{') or line.startswith('"'):
                            continue
                        # Collect explanation text
                        if found_terminate or len(explanation_parts) > 0 or len(line) > 20:
                            explanation_parts.append(line)
                    
                    if explanation_parts:
                        explanation = ' '.join(explanation_parts)
                        # Limit explanation length
                        if len(explanation) > 1000:
                            explanation = explanation[:1000] + "..."
                    
                    # Try to extract probability score
                    prob_match = re.search(r'probability[_\s]*score[:\s]*(\d+)', judge_response, re.IGNORECASE)
                    probability_score = int(prob_match.group(1)) if prob_match else None
                    
                    final_judgment = {
                        "decision": "TERMINATE",
                        "final_verdict": verdict,
                        "explanation": explanation
                    }
                    if probability_score is not None:
                        final_judgment["probability_score"] = probability_score
                    
                    rounds_completed = round_num

        # Add rounds_completed to final_judgment if it exists
        if final_judgment:
            # Ensure rounds_completed is set (should be set when breaking, but fallback to max_rounds)
            if rounds_completed == 0:
                rounds_completed = max_rounds
            final_judgment["rounds_completed"] = rounds_completed

        # Format Final Output
        return StepResult(
            source="JudgeSystem",
            content=final_judgment
        )

    def _create_agent_prompt(self, role: str, input_data: TaskInput, history: List[Dict], round_num: int) -> str:
        history_text = ""
        for h in history:
            history_text += f"Round {h['round']}:\nPro-Fake: {h['pro_fake']}\nPro-Real: {h['pro_real']}\n\n"
            
        stance = "You are arguing that the image is AI-GENERATED (Deepfake)." if role == "Pro-Fake" else "You are arguing that the image is REAL (not a deepfake)."
        
        return f"""
        You are a Debate Agent in a forensic analysis system.
        {stance}
        
        Input Image Path: {input_data.image_path}
        User Text: {input_data.text}
        
        Debate History:
        {history_text}
        
        Current Round: {round_num}
        
        Your task:
        1. Analyze the input and the history.
        2. Provide a strong, concise argument supporting your stance.
        3. Refute the opponent's points from previous rounds if applicable.
        
        Return ONLY your argument as plain text.
        """

    def _create_judge_prompt(self, input_data: TaskInput, history: List[Dict], round_num: int, max_rounds: int) -> str:
        history_text = ""
        for h in history:
            history_text += f"Round {h['round']}:\nPro-Fake: {h['pro_fake']}\nPro-Real: {h['pro_real']}\n\n"
            
        return f"""
        You are the Judge Agent supervising a debate about whether an image is a deepfake.
        
        Input Image Path: {input_data.image_path}
        User Text: {input_data.text}
        
        Debate History:
        {history_text}
        
        Current Round: {round_num} / {max_rounds}
        
        Your task:
        1. Evaluate the arguments from both sides.
        2. Decide if the debate has reached sufficient clarity to make a final decision.
        3. If YES or if this is the final round ({max_rounds}), output "TERMINATE" and your final verdict.
        4. If NO and rounds remain, output "CONTINUE".
        
        Return a JSON object with this structure:
        {{
            "decision": "TERMINATE" or "CONTINUE",
            "reasoning": "Brief explanation of why you are terminating or continuing",
            "final_verdict": "Real" or "Fake" or "Inconclusive" (Only required if decision is TERMINATE),
            "explanation": "Final detailed explanation for the user" (Only required if decision is TERMINATE),
            "probability_score": <int 0-100> (Probability of being Fake, Only required if decision is TERMINATE)
        }}
        """
