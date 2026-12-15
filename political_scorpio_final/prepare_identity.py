from pathlib import Path
import argparse, subprocess, sys
import cv2

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'
ASSETS.mkdir(exist_ok=True)

def main():
    p = argparse.ArgumentParser(description='Create your local presenter and voice reference from your own video.')
    p.add_argument('--video', required=True, help='Path to your own MP4/MOV video')
    args = p.parse_args()
    video = Path(args.video).expanduser().resolve()
    if not video.exists():
        sys.exit(f'Video not found: {video}')
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit('Could not open video. Try an MP4 file.')
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.set(cv2.CAP_PROP_POS_MSEC, min(5000, max(0, frames / fps * 500)) if frames else 0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit('Could not extract a clear video frame.')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(70,70))
    h, w = frame.shape[:2]
    if len(faces):
        x,y,fw,fh = max(faces, key=lambda r:r[2]*r[3])
        pad = int(max(fw,fh)*0.55)
        x1,y1=max(0,x-pad),max(0,y-pad)
        x2,y2=min(w,x+fw+pad),min(h,y+fh+pad)
        crop=frame[y1:y2,x1:x2]
    else:
        # Keep a centered upper-body crop if face detection misses.
        crop=frame[:int(h*.78), max(0,int(w*.12)):min(w,int(w*.88))]
    image_path=ASSETS/'presenter_reference.jpg'
    cv2.imwrite(str(image_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    audio_path=ASSETS/'voice_reference.wav'
    cmd=['ffmpeg','-y','-i',str(video),'-vn','-ac','1','-ar','24000','-af','highpass=f=80,lowpass=f=9000,loudnorm',str(audio_path)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        sys.exit('FFmpeg not found. Install FFmpeg and add its bin folder to Windows PATH, then rerun.')
    except subprocess.CalledProcessError:
        sys.exit('Audio extraction failed. Check that your video contains audio.')
    print('Identity references prepared:')
    print(f'  Presenter photo: {image_path}')
    print(f'  Voice reference: {audio_path}')
    print('Use a clean 30–90 second speech clip for best voice similarity. Your original video is not uploaded by this script.')

if __name__ == '__main__': main()
