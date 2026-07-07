"""Canonical schema and common Apify column aliases."""

POST_COLUMNS = [
    "platform",
    "post_id",
    "author",
    "text",
    "created_at",
    "like_count",
    "reply_count",
    "repost_count",
    "mentions",
]

INTERACTION_COLUMNS = [
    "platform",
    "post_id",
    "source",
    "target",
    "interaction_type",
    "created_at",
]

ALIASES = {
    "post_id": [
        "post_id",
        "postId",
        "tweet_id",
        "tweetId",
        "id",
        "rest_id",
        "code",
    ],
    "author": [
        "author_username",
        "authorUsername",
        "username",
        "user.username",
        "user/username",
        "ownerUsername",
        "screen_name",
        "author",
        "user",
    ],
    "text": [
        "text",
        "fullText",
        "full_text",
        "tweetText",
        "caption",
        "content",
    ],
    "created_at": [
        "created_at",
        "createdAt",
        "postedAt",
        "timestamp",
        "date",
    ],
    "like_count": ["like_count", "likeCount", "likes", "favoriteCount"],
    "reply_count": ["reply_count", "replyCount", "replies"],
    "repost_count": [
        "repost_count",
        "repostCount",
        "retweetCount",
        "retweets",
    ],
    "mentions": [
        "mentions",
        "user_mentions",
        "entities.user_mentions",
        "entities/user_mentions",
    ],
    "reply_target": [
        "reply_to_username",
        "replyToUsername",
        "inReplyToUserName",
        "inReplyToUsername",
        "parentPostAuthor",
        "replyTo",
    ],
    "repost_target": [
        "repost_target",
        "repostedPostAuthor",
        "retweetedUser",
        "retweetedUser.username",
        "quotedPostAuthor",
    ],
    "is_reply": ["is_reply", "isReply"],
    "is_repost": ["is_repost", "isRepost", "isRetweet", "isQuote"],
}

