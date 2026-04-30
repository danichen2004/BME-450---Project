import os
from collections import deque

import cv2
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
import torchvision.models as models


CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "resnet18_finetuned.pth")
IMAGE_SIZE = 384
AVERAGE_WINDOW = 8

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
	transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
	transforms.ToTensor(),
	transforms.Normalize(mean=mean, std=std),
])


def build_model(num_classes: int) -> nn.Module:
	model = models.resnet18(weights=None)
	num_features = model.fc.in_features
	model.fc = nn.Linear(num_features, num_classes)
	return model


def load_checkpoint(path: str, device: torch.device):
	if not os.path.exists(path):
		raise FileNotFoundError(
			f"Checkpoint not found: {path}. Run your training script first to create resnet18_finetuned.pth."
		)

	checkpoint = torch.load(path, map_location=device)
	num_classes = checkpoint["num_classes"]
	class_names = checkpoint["class_names"]

	model = build_model(num_classes)
	model.load_state_dict(checkpoint["model_state_dict"])
	model.to(device)
	model.eval()

	return model, class_names


def predict_frame(model: nn.Module, frame_bgr, device: torch.device, class_names):
	frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
	image = Image.fromarray(frame_rgb)
	input_tensor = preprocess(image).unsqueeze(0).to(device)

	with torch.no_grad():
		logits = model(input_tensor)
		probabilities = torch.softmax(logits, dim=1)[0].detach().cpu()
		confidence, predicted_index = torch.max(probabilities, dim=0)

	predicted_label = class_names[predicted_index.item()]
	return predicted_label, confidence.item(), probabilities


def main():
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using device: {device}")

	model, class_names = load_checkpoint(CHECKPOINT_PATH, device)
	print(f"Loaded model with classes: {class_names}")

	camera = cv2.VideoCapture(0)
	if not camera.isOpened():
		raise RuntimeError("Could not open the default camera.")

	print("Press 'f' to freeze/unfreeze the feed. Press 'q' to quit.")

	frozen = False
	frozen_frame = None
	frozen_label = ""
	frozen_confidence = 0.0
	probability_history = deque(maxlen=AVERAGE_WINDOW)

	while True:
		success, frame = camera.read()
		if not success:
			print("Failed to read from camera.")
			break

		if not frozen:
			predicted_label, confidence, probabilities = predict_frame(model, frame, device, class_names)
			probability_history.append(probabilities)
			averaged_probabilities = torch.stack(list(probability_history)).mean(dim=0) if probability_history else probabilities
			confidence, predicted_index = torch.max(averaged_probabilities, dim=0)
			predicted_label = class_names[predicted_index.item()]
			frozen_frame = frame.copy()
			frozen_label = predicted_label
			frozen_confidence = confidence
			display_frame = frame
			status_text = f"LIVE AVG {len(probability_history)}/{AVERAGE_WINDOW}"
		else:
			display_frame = frozen_frame if frozen_frame is not None else frame
			predicted_label = frozen_label
			confidence = frozen_confidence
			status_text = "FROZEN"

		text = f"{predicted_label}: {confidence * 100:.1f}%"
		cv2.putText(display_frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
		cv2.putText(display_frame, f"Live Hair Classification - {status_text}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
		cv2.putText(display_frame, "Press f to freeze/unfreeze, q to quit", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

		cv2.imshow("Hair Classification Feed", display_frame)

		key = cv2.waitKey(1) & 0xFF
		if key == ord("q"):
			break
		if key == ord("f"):
			frozen = not frozen
			if frozen:
				print("Feed frozen.")
			else:
				print("Feed unfrozen.")

	camera.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
