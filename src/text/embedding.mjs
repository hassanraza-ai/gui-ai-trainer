export const textFeatures = 384;
export const textTokens = 128;
export const textLimit = 8_000;

export function cleanText(raw) {
  const text = raw.replace(/\r\n?/g, '\n').trim();
  if (!text || text.length > textLimit || text.includes('\0')) throw new Error(`Enter 1–${textLimit.toLocaleString()} characters of plain text.`);
  return text;
}

export function embedText(tokenizer, Tensor, session) {
  return async raw => {
    const { ids, attention_mask: mask } = tokenizer.encode(cleanText(raw), { add_special_tokens: true });
    const tokens = ids.filter((_id, index) => mask[index]);
    // Preserve the first 126 WordPieces and both BERT boundary tokens.
    if (tokens.length > textTokens) tokens.splice(textTokens - 1, tokens.length, tokens.at(-1));
    const shape = [1, tokens.length];
    const output = await session.run({
      input_ids: new Tensor('int64', BigInt64Array.from(tokens, value => BigInt(value)), shape),
      attention_mask: new Tensor('int64', new BigInt64Array(tokens.length).fill(1n), shape),
      token_type_ids: new Tensor('int64', new BigInt64Array(tokens.length), shape),
    });
    const activations = output.last_hidden_state?.data;
    if (!(activations instanceof Float32Array) || activations.length !== tokens.length * textFeatures) throw new Error('MiniLM returned an invalid embedding.');
    const vector = new Float32Array(textFeatures);
    for (let offset = 0; offset < activations.length; offset += textFeatures) {
      for (let feature = 0; feature < vector.length; feature++) vector[feature] += activations[offset + feature];
    }
    const norm = Math.hypot(...vector) || 1;
    return vector.map(value => value / norm);
  };
}
