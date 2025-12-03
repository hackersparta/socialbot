# Automatic YouTube upload (OAuth)

from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
import os

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
VIDEO = "final_video.mp4"

def authenticate():
    flow = InstalledAppFlow.from_client_secrets_file("client_secrets.json", SCOPES)
    creds = flow.run_local_server(port=0)
    return build("youtube", "v3", credentials=creds)

def upload():
    if not os.path.exists(VIDEO):
        print("Video not found!")
        return

    youtube = authenticate()

    request = youtube.videos().insert(
        part="snippet,status",
        body={
            "snippet": {
                "title": "Motivational Short",
                "description": "AI generated motivational short",
                "tags": ["motivation", "shorts", "ai"]
            },
            "status": {"privacyStatus": "public"}
        },
        media_body=MediaFileUpload(VIDEO, chunksize=-1, resumable=True)
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"Uploaded {status.progress()*100:.1f}%")

    print("Upload complete. Video ID:", response["id"])

if __name__ == "__main__":
    upload()
