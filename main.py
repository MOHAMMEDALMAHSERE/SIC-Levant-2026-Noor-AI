
from sign_lookup import lookup_signs
from video_player import play_videos


def process_sentence(sentence):

    print("\nInput:", sentence)

    # Search for signs and resolve video paths
    result = lookup_signs(sentence)

    print("Status:", result["status"])
    print("Sign IDs:", result["sign_ids"])
    print("Missing Units:", result["missing_units"])

    # Extract actual video file paths
    video_items = result["video_paths"]

    video_paths = [
        item["video_path"]
        for item in video_items
    ]

    print("\nFound videos:", len(video_paths))

    # Play videos
    if video_paths:
        play_videos(video_paths)
    else:
        print("No videos available to play.")

    if result["missing_videos"]:
        print("Missing video files:", result["missing_videos"])


if __name__ == "__main__":

    sentence = "بدي أشرب مي وآكل تفاحة"

    process_sentence(sentence)
