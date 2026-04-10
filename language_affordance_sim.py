import pybullet as p
import pybullet_data
import time
import numpy as np
from sentence_transformers import SentenceTransformer

# -----------------------------
# 1. Load Text Encoder
# -----------------------------
text_model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# 2. Define Action Space
# -----------------------------
ACTIONS = ["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "PUSH", "PICK"]

# -----------------------------
# 3. Language → Affordance Mapping
# -----------------------------
def infer_affordances(command: str):
    command = command.lower()

    affordances = {
        "pushable": False,
        "pickable": False,
        "navigation": False
    }

    if "push" in command:
        affordances["pushable"] = True
    if "pick" in command or "grab" in command:
        affordances["pickable"] = True
    if "go" in command or "move" in command:
        affordances["navigation"] = True

    return affordances

# -----------------------------
# 4. Action Mask from Affordances
# -----------------------------
def action_mask(affordances):
    mask = {
        "MOVE_FORWARD": affordances["navigation"],
        "TURN_LEFT": affordances["navigation"],
        "TURN_RIGHT": affordances["navigation"],
        "PUSH": affordances["pushable"],
        "PICK": affordances["pickable"]
    }
    return mask

# -----------------------------
# 5. PyBullet Environment
# -----------------------------
def setup_environment():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)

    p.loadURDF("plane.urdf")

    robot = p.loadURDF("r2d2.urdf", [0, 0, 0.1])
    box = p.loadURDF("cube_small.urdf", [1, 0, 0.05])

    return robot, box

# -----------------------------
# 6. Simple Controller
# -----------------------------
def execute_action(robot, box, action):
    if action == "MOVE_FORWARD":
        p.resetBaseVelocity(robot, linearVelocity=[0.5, 0, 0])
    elif action == "TURN_LEFT":
        p.resetBaseVelocity(robot, angularVelocity=[0, 0, 1])
    elif action == "TURN_RIGHT":
        p.resetBaseVelocity(robot, angularVelocity=[0, 0, -1])
    elif action == "PUSH":
        p.applyExternalForce(
            box,
            -1,
            forceObj=[10, 0, 0],
            posObj=[0, 0, 0],
            flags=p.WORLD_FRAME
        )
    elif action == "PICK":
        print("Pick not possible: No gripper!")

# -----------------------------
# 7. MAIN LOOP
# -----------------------------
def main():
    command = "push the box"
    print(f"\nLanguage Command: {command}")

    # Encode command (for extensibility)
    embedding = text_model.encode(command)

    affordances = infer_affordances(command)
    mask = action_mask(affordances)

    print("Affordances:", affordances)
    print("Action Mask:", mask)

    robot, box = setup_environment()

    for _ in range(300):
        for action, allowed in mask.items():
            if allowed:
                print(f"Executing action: {action}")
                execute_action(robot, box, action)
                break

        p.stepSimulation()
        time.sleep(1. / 240.)

    p.disconnect()

if __name__ == "__main__":
    main()
