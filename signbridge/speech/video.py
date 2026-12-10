"""Combine sign clips into a browser-playable video."""

import subprocess
from pathlib import Path

import cv2

from signbridge.paths import EXPORT_DIR

OUTPUT_FPS = 25
OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 480


def resize_frame(frame):
    height, width = frame.shape[:2]

    scale = min(
        OUTPUT_WIDTH / width,
        OUTPUT_HEIGHT / height
    )

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
        frame,
        (new_width, new_height)
    )

    canvas = frame.copy()
    canvas = cv2.resize(
        canvas,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT)
    )

    canvas[:] = 0

    x = (OUTPUT_WIDTH - new_width) // 2
    y = (OUTPUT_HEIGHT - new_height) // 2

    canvas[
        y:y + new_height,
        x:x + new_width
    ] = resized

    return canvas


def combine_sign_videos(sequence, output_path=None):
    if output_path is None:
        output_path = EXPORT_DIR / "combined_sign.mp4"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Temporary video before H.264 conversion
    temp_path = output_path.parent / "combined_temp.mp4"

    writer = None
    combined_count = 0
    missing = []

    try:

        # ------------------------------------------
        # STEP 1: COMBINE SOURCE VIDEOS
        # ------------------------------------------

        for item in sequence:

            if item.get("type") != "video":
                missing.append(item.get("text", "Unknown"))
                continue

            video_path = Path(item["path"])

            if not video_path.exists():
                missing.append(item["text"])
                continue

            cap = cv2.VideoCapture(str(video_path))

            if not cap.isOpened():
                missing.append(item["text"])
                cap.release()
                continue

            source_fps = cap.get(cv2.CAP_PROP_FPS)

            if not source_fps or source_fps <= 0:
                source_fps = OUTPUT_FPS

            if writer is None:

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                writer = cv2.VideoWriter(
                    str(temp_path),
                    fourcc,
                    OUTPUT_FPS,
                    (OUTPUT_WIDTH, OUTPUT_HEIGHT)
                )

                if not writer.isOpened():
                    cap.release()
                    raise RuntimeError(
                        "Could not create temporary video."
                    )

            frame_counter = 0.0
            frames_written = 0

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_counter += OUTPUT_FPS / source_fps

                while frame_counter >= 1:

                    final_frame = resize_frame(frame)

                    writer.write(final_frame)

                    frame_counter -= 1
                    frames_written += 1

            cap.release()

            if frames_written > 0:
                combined_count += 1
            else:
                missing.append(item["text"])

        if writer is not None:
            writer.release()
            writer = None

        if combined_count == 0:
            return {
                "success": False,
                "path": None,
                "error": "No valid sign videos found.",
                "missing": missing
            }

        if not temp_path.exists() or temp_path.stat().st_size == 0:
            return {
                "success": False,
                "path": None,
                "error": "Temporary video is empty.",
                "missing": missing
            }

        # ------------------------------------------
        # STEP 2: CONVERT TO H.264
        # ------------------------------------------

        command = [
            "ffmpeg",
            "-y",
            "-i", str(temp_path),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(output_path)
        ]

        conversion = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False
        )

        if conversion.returncode != 0:

            error_message = conversion.stderr[-2000:]

            return {
                "success": False,
                "path": None,
                "error": error_message,
                "missing": missing
            }

        # ------------------------------------------
        # STEP 3: VERIFY FINAL VIDEO
        # ------------------------------------------

        if not output_path.exists() or output_path.stat().st_size == 0:

            return {
                "success": False,
                "path": None,
                "error": "H.264 video was not created.",
                "missing": missing
            }

        return {
            "success": True,
            "path": output_path,
            "error": None,
            "missing": missing,
            "combined_count": combined_count
        }

    except Exception as error:

        return {
            "success": False,
            "path": None,
            "error": str(error),
            "missing": missing
        }

    finally:

        if writer is not None:
            writer.release()

        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
