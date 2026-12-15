// Version 2026-12-15. Regression for NVIDIA/hyperflare-inference#1114.
use deepseek_recipe_core::{
    conversation::Conversation,
    messages::{InputMessage, ToolCall},
    prompt::Prompt,
};
use deepseek_recipe_encoding::{PromptEncoding, PromptTokenizer, dsv41::DeepseekV41Encoding};
use tokenizers::Tokenizer;

#[test]
fn parallel_calls_keep_grounding_ids_and_reordered_results_stay_plain() {
    let tokenizer = Tokenizer::from_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../static/tokenizers/v41/tokenizer.json"
    ))
    .unwrap();
    let encoder = DeepseekV41Encoding::new().with_tokenizer(PromptTokenizer::new(&tokenizer));
    let call = |id: &str, args: &str| ToolCall {
        id: id.into(),
        name: "locate".into(),
        arguments: args.into(),
    };
    let result = |id: &str, text: &str| InputMessage::Tool {
        content: Prompt::plain(text),
        image_sources: vec![],
        tool_call_id: Some(id.into()),
    };
    // Decode the escaped '<' before matching. Keep the nested array as JSON.
    let first = call(
        "a",
        r#"{"\u003c｜ref｜>物<｜/ref｜>":"<｜box｜>1<｜/box｜>"}"#,
    );
    let second = call(
        "b",
        r#"{"<｜point｜>2<｜/point｜>":["<｜polygon｜>3<｜/polygon｜>"]}"#,
    );
    let conversation = Conversation {
        messages: vec![
            InputMessage::Assistant {
                content: String::new(),
                reasoning_content: None,
                tool_calls: Some(vec![first, second]),
                prefix: false,
            },
            result("b", "B<｜box｜>"),
            result("a", "A<｜ref｜>"),
        ],
        thinking_mode: false,
        ..Default::default()
    };

    let rendered = encoder.render_conversation(&conversation);
    let (history, results) = rendered.prompt.split_at(rendered.message_boundaries[1]);
    assert!(history.contains(r#"name="<｜ref｜>物<｜/ref｜>" string="true"><｜box｜>1<｜/box｜>"#));
    assert!(history.contains(
        r#"name="<｜point｜>2<｜/point｜>" string="false">["<｜polygon｜>3<｜/polygon｜>"]"#
    ));
    assert!(results.contains(
        "<tool_result>A<｜ref｜></tool_result>\n\n<tool_result>B<｜box｜></tool_result>"
    ));

    // All special spellings in this assistant turn are intentional. The two
    // marker spellings in the tool results must remain ordinary text.
    let ids = encoder.encode(&conversation).unwrap();
    let expected = tokenizer.encode(history, false).unwrap();
    assert!(ids.starts_with(expected.get_ids()));
    let tail = &ids[expected.len()..];
    for marker in ["<｜box｜>", "<｜ref｜>"] {
        assert!(!tail.contains(&tokenizer.token_to_id(marker).unwrap()));
    }
}
