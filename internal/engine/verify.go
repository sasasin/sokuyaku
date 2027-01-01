package engine

import "fmt"

func (e *Engine) validateVerifyArgs(tokens []int32, startPos, slot int) error {
	if len(tokens) == 0 || len(tokens) > e.MaxVerify || len(tokens) > maxFP32Batch {
		return fmt.Errorf("verify length %d out of range [1, %d]", len(tokens), min(e.MaxVerify, maxFP32Batch))
	}
	if startPos < 0 || startPos+len(tokens) > e.MaxCtx {
		return fmt.Errorf("verify range [%d, %d) exceeds max context %d", startPos, startPos+len(tokens), e.MaxCtx)
	}
	if slot < 0 || slot >= e.MaxBatch {
		return fmt.Errorf("verify slot %d out of range [0, %d)", slot, e.MaxBatch)
	}
	for i, tok := range tokens {
		if tok < 0 || int(tok) >= e.Config.VocabSize {
			return fmt.Errorf("verify[%d] token %d out of vocab [0, %d)", i, tok, e.Config.VocabSize)
		}
	}
	return nil
}

// ForwardVerify runs one batched forward pass over contiguous draft tokens [startPos, startPos+len(tokens))
// inside a single KV slot and returns argmax predictions for every position.
// Because SWA layers reserve prefillMaxT headroom beyond the window and attention strictly masks t <= pos,
// rejected tail entries at >= validLen are ignored after RollbackKV without GPU copies.
func (e *Engine) ForwardVerify(tokens []int32, startPos, slot int, wantLogits bool) ([]int32, error) {
	if err := e.validateVerifyArgs(tokens, startPos, slot); err != nil {
		return nil, err
	}
	items := make([]BatchItem, len(tokens))
	for i, tok := range tokens {
		items[i] = BatchItem{Token: tok, Pos: startPos + i, Slot: slot}
	}
	// Use strict FP32 batched matvec (allowCoop=false) so verification matches B=1 argmax bit-for-bit.
	return e.executeBatchStep(items, wantLogits, true, false)
}

// VerifyLogits returns the logit slice for verified position idx after ForwardVerify(..., true).
func (e *Engine) VerifyLogits(idx int) []float32 {
	vocab := e.Config.VocabSize
	if idx < 0 || idx >= e.MaxVerify || vocab <= 0 {
		return nil
	}
	start := idx * vocab
	if start+vocab > len(e.scratch.logitsPtr) {
		return nil
	}
	return e.scratch.logitsPtr[start : start+vocab]
}

// RollbackKV validates and marks KV cache positions >= validLen in slot as discarded.
// Rejected draft entries are never referenced by attention (strict t <= pos mask) and are
// safely overwritten by subsequent writes, making rollback O(1) with zero GPU transfers.
func (e *Engine) RollbackKV(slot, validLen int) error {
	if slot < 0 || slot >= e.MaxBatch {
		return fmt.Errorf("rollback slot %d out of range [0, %d)", slot, e.MaxBatch)
	}
	if validLen < 0 || validLen > e.MaxCtx {
		return fmt.Errorf("rollback validLen %d out of range [0, %d]", validLen, e.MaxCtx)
	}
	return nil
}
