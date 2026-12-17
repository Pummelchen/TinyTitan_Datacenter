#!/usr/bin/env node
'use strict';

// Loopback bridge for Claude Desktop -> TTDD.
//
// Claude Desktop's third-party gateway mode rejects model IDs that do not look
// like Anthropic model routes. This bridge keeps the Claude-facing model ID
// (for example claude-sonnet-4-6), rewrites the top-level JSON "model" field to
// the TTDD model immediately before forwarding, and relays streaming responses
// without buffering. It binds only to loopback.

const http = require('http');
const { URL } = require('url');

const listenHost = process.env.TTDD_BRIDGE_HOST || '127.0.0.1';
const listenPort = Number.parseInt(process.env.TTDD_BRIDGE_PORT || '18081', 10);
const upstream = new URL(process.env.TTDD_BRIDGE_UPSTREAM || 'http://127.0.0.1:18080');
const targetModel = process.env.TTDD_BRIDGE_MODEL || 'qwen3.8-flash-next';
const logPath = process.env.TTDD_BRIDGE_LOG || '';

function log(message) {
  const line = `${new Date().toISOString()} ${message}`;
  if (logPath) {
    require('fs').appendFile(logPath, `${line}\n`, () => {});
  } else {
    console.error(line);
  }
}

function requestSummary(body) {
  if (body.length === 0) return '';
  let parsed;
  try {
    parsed = JSON.parse(body.toString('utf8'));
  } catch (_) {
    return '';
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return '';
  const parts = [];
  if (typeof parsed.model === 'string') parts.push(`source-model=${parsed.model}`);
  if (typeof parsed.stream === 'boolean') parts.push(`stream=${parsed.stream}`);
  if (typeof parsed.max_tokens === 'number') parts.push(`max_tokens=${parsed.max_tokens}`);
  if (Array.isArray(parsed.messages)) parts.push(`messages=${parsed.messages.length}`);
  if (Array.isArray(parsed.tools)) parts.push(`tools=${parsed.tools.length}`);
  if (typeof parsed.system === 'string') parts.push(`system_chars=${parsed.system.length}`);
  return parts.join(' ');
}

function rewriteModel(body) {
  if (body.length === 0) return { body, changed: false };
  const trimmed = body.toString('utf8').trimStart();
  if (!trimmed.startsWith('{')) return { body, changed: false };
  let parsed;
  try {
    parsed = JSON.parse(body.toString('utf8'));
  } catch (_) {
    return { body, changed: false };
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)
      || typeof parsed.model !== 'string'
      || parsed.model === targetModel) {
    return { body, changed: false };
  }
  const source = parsed.model;
  parsed.model = targetModel;
  return { body: Buffer.from(JSON.stringify(parsed)), changed: true, source };
}


function parseJSONBody(body) {
  if (body.length === 0) return null;
  try {
    const parsed = JSON.parse(body.toString('utf8'));
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : null;
  } catch (_) {
    return null;
  }
}

// Claude Desktop probes a gateway with a one-message, max_tokens=1 request.
// That probe would otherwise queue behind a long TTDD prefill and report a
// false unreachable state. Answer only that shape, and only when TTDD's /ready
// endpoint is actually reachable. Set TTDD_BRIDGE_STUB_HEALTH=0 to disable.
function healthProbe(body) {
  if (process.env.TTDD_BRIDGE_STUB_HEALTH === '0') return null;
  const parsed = parseJSONBody(body);
  if (!parsed || parsed.max_tokens !== 1 || parsed.stream === true
      || parsed.system !== undefined || !Array.isArray(parsed.messages)
      || parsed.messages.length !== 1 || Array.isArray(parsed.tools)) {
    return null;
  }
  if (typeof parsed.model !== 'string') return null;
  return parsed.model;
}

function upstreamReady(callback) {
  let settled = false;
  const done = (ready) => {
    if (settled) return;
    settled = true;
    callback(ready);
  };
  const request = http.request({
    protocol: upstream.protocol,
    hostname: upstream.hostname,
    port: upstream.port || 80,
    method: 'GET',
    path: '/ready',
    timeout: 2000,
  }, (response) => {
    response.resume();
    response.on('end', () => done(response.statusCode === 200));
  });
  request.on('timeout', () => {
    request.destroy();
    done(false);
  });
  request.on('error', () => done(false));
  request.end();
}

function sendHealthResponse(res, model) {
  const object = {
    id: 'msg_ttdd_health',
    type: 'message',
    role: 'assistant',
    model,
    content: [{ type: 'text', text: 'ok' }],
    stop_reason: 'end_turn',
    stop_sequence: null,
    usage: { input_tokens: 1, output_tokens: 1 },
  };
  sendJSON(res, 200, object);
}

function sendJSON(res, statusCode, object) {
  if (res.headersSent) {
    res.end();
    return;
  }
  const body = Buffer.from(JSON.stringify(object));
  res.writeHead(statusCode, {
    'content-type': 'application/json',
    'content-length': String(body.length),
    'cache-control': 'no-store',
  });
  res.end(body);
}

const server = http.createServer((req, res) => {
  const started = Date.now();
  if (req.method === 'HEAD' && (req.url || '/') === '/') {
    res.writeHead(200, { 'content-type': 'application/json', 'content-length': '0' });
    res.end();
    return;
  }
  const chunks = [];
  req.on('data', (chunk) => chunks.push(chunk));
  req.on('error', () => sendJSON(res, 400, {
    type: 'error',
    error: { type: 'invalid_request_error', message: 'request stream failed' },
  }));
  req.on('end', () => {
    let body = Buffer.concat(chunks);
    let sourceModel = null;
    const summary = requestSummary(body);
    if ((req.url || '') === '/v1/messages') {
      const probeModel = healthProbe(body);
      if (probeModel) {
        log(`POST /v1/messages health-probe model=${probeModel}; checking upstream /ready`);
        upstreamReady((ready) => {
          if (ready) {
            log(`POST /v1/messages health-probe model=${probeModel} -> local ok`);
            sendHealthResponse(res, probeModel);
          } else {
            log(`POST /v1/messages health-probe model=${probeModel} -> upstream not ready`);
            sendJSON(res, 503, {
              type: 'error',
              error: { type: 'api_error', message: 'TTDD gateway is not ready' },
            });
          }
        });
        return;
      }
    }
    if (summary) log(`${req.method} ${req.url} ${summary}`);
    if (req.method === 'POST'
        && (req.headers['content-type'] || '').toLowerCase().includes('application/json')) {
      const rewritten = rewriteModel(body);
      body = rewritten.body;
      if (rewritten.changed) sourceModel = rewritten.source;
    }

    const headers = { ...req.headers };
    delete headers.host;
    delete headers.connection;
    delete headers['content-length'];
    delete headers['transfer-encoding'];
    delete headers.expect;
    headers['content-length'] = String(body.length);
    headers.host = upstream.host;

    const targetPath = req.url || '/';
    const upstreamRequest = http.request({
      protocol: upstream.protocol,
      hostname: upstream.hostname,
      port: upstream.port || 80,
      method: req.method,
      path: targetPath,
      headers,
    }, (upstreamResponse) => {
      const responseHeaders = { ...upstreamResponse.headers };
      delete responseHeaders.connection;
      delete responseHeaders['keep-alive'];
      delete responseHeaders['transfer-encoding'];
      res.writeHead(
        upstreamResponse.statusCode || 502,
        upstreamResponse.statusMessage,
        responseHeaders);
      upstreamResponse.on('error', () => res.destroy());
      upstreamResponse.pipe(res);
      res.on('finish', () => {
        log(`${req.method} ${targetPath} model=${sourceModel ?? '-'} -> ${targetModel} status=${upstreamResponse.statusCode} ms=${Date.now() - started}`);
      });
    });

    upstreamRequest.on('error', (error) => {
      log(`${req.method} ${targetPath} upstream-error=${error.message}`);
      sendJSON(res, 502, {
        type: 'error',
        error: {
          type: 'api_error',
          message: `TTDD gateway unavailable: ${error.message}`,
        },
      });
    });

    req.on('aborted', () => upstreamRequest.destroy());
    res.on('close', () => {
      if (!res.writableEnded) upstreamRequest.destroy();
    });

    upstreamRequest.end(body);
  });
});

server.on('error', (error) => {
  log(`proxy-error ${error.message}`);
  process.exitCode = 1;
});

server.listen(listenPort, listenHost, () => {
  log(`listening http://${listenHost}:${listenPort} -> ${upstream.href} model=${targetModel}`);
});
