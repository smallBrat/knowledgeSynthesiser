/// Flutter Client for Lecture Flashcard API
/// 
/// Ready-to-use service class for Android/iOS apps
/// 
/// Setup:
///   1. Add to pubspec.yaml:
///      http: ^1.1.0
///      dio: ^5.3.0
///   
///   2. Import:
///      import 'flutter_client.dart';
///   
///   3. Use:
///      final service = LectureServiceClient('https://api.example.com');
///      final result = await service.transcribe(url: 'https://youtube.com/...');

import 'package:http/http.dart' as http;
import 'package:dio/dio.dart';
import 'dart:convert';
import 'dart:async';

// ============================================================================
// MODELS
// ============================================================================

class TranscribeResult {
  final bool success;
  final String transcript;
  final String language;
  final String? savedTo;
  final String? error;

  TranscribeResult({
    required this.success,
    required this.transcript,
    required this.language,
    this.savedTo,
    this.error,
  });

  factory TranscribeResult.fromJson(Map<String, dynamic> json) {
    return TranscribeResult(
      success: json['success'] ?? false,
      transcript: json['transcript'] ?? '',
      language: json['language'] ?? 'unknown',
      savedTo: json['saved_to'],
      error: json['error'],
    );
  }
}

class SummaryResult {
  final bool success;
  final String summary;
  final String? savedTo;
  final String? error;

  SummaryResult({
    required this.success,
    required this.summary,
    this.savedTo,
    this.error,
  });

  factory SummaryResult.fromJson(Map<String, dynamic> json) {
    return SummaryResult(
      success: json['success'] ?? false,
      summary: json['summary'] ?? '',
      savedTo: json['saved_to'],
      error: json['error'],
    );
  }
}

class Flashcard {
  final String id;
  final String question;
  final String answer;

  Flashcard({
    required this.id,
    required this.question,
    required this.answer,
  });

  factory Flashcard.fromJson(Map<String, dynamic> json) {
    return Flashcard(
      id: json['id'] ?? '',
      question: json['question'] ?? '',
      answer: json['answer'] ?? '',
    );
  }
}

class FlashcardsResult {
  final bool success;
  final String topic;
  final List<Flashcard> flashcards;
  final String? savedTo;
  final String? error;

  FlashcardsResult({
    required this.success,
    required this.topic,
    required this.flashcards,
    this.savedTo,
    this.error,
  });

  factory FlashcardsResult.fromJson(Map<String, dynamic> json) {
    final flashcardsData = json['flashcards'] as Map<String, dynamic>?;
    final cardsList = (flashcardsData?['flashcards'] as List? ?? [])
        .map((c) => Flashcard.fromJson(c as Map<String, dynamic>))
        .toList();

    return FlashcardsResult(
      success: json['success'] ?? false,
      topic: flashcardsData?['topic'] ?? 'Unknown',
      flashcards: cardsList,
      savedTo: json['saved_to'],
      error: json['error'],
    );
  }
}

class MindmapNode {
  final String name;
  final List<MindmapNode> children;

  MindmapNode({
    required this.name,
    required this.children,
  });

  factory MindmapNode.fromJson(Map<String, dynamic> json) {
    final children = (json['children'] as List? ?? [])
        .map((c) => MindmapNode.fromJson(c as Map<String, dynamic>))
        .toList();

    return MindmapNode(
      name: json['name'] ?? 'Unknown',
      children: children,
    );
  }
}

class MindmapResult {
  final bool success;
  final MindmapNode mindmap;
  final String? savedTo;
  final String? error;

  MindmapResult({
    required this.success,
    required this.mindmap,
    this.savedTo,
    this.error,
  });

  factory MindmapResult.fromJson(Map<String, dynamic> json) {
    final mindmapData = json['mindmap'] as Map<String, dynamic>? ?? {};
    
    return MindmapResult(
      success: json['success'] ?? false,
      mindmap: MindmapNode.fromJson(mindmapData),
      savedTo: json['saved_to'],
      error: json['error'],
    );
  }
}

class RAGResult {
  final bool success;
  final String query;
  final String answer;
  final int contextChunks;
  final List<String> sources;
  final String? error;

  RAGResult({
    required this.success,
    required this.query,
    required this.answer,
    required this.contextChunks,
    required this.sources,
    this.error,
  });

  factory RAGResult.fromJson(Map<String, dynamic> json) {
    return RAGResult(
      success: json['success'] ?? false,
      query: json['query'] ?? '',
      answer: json['answer'] ?? '',
      contextChunks: json['context_chunks'] ?? 0,
      sources: List<String>.from(json['sources'] ?? []),
      error: json['error'],
    );
  }
}

class ChatResult {
  final bool success;
  final String sessionId;
  final String reply;
  final int turn;
  final String? error;

  ChatResult({
    required this.success,
    required this.sessionId,
    required this.reply,
    required this.turn,
    this.error,
  });

  factory ChatResult.fromJson(Map<String, dynamic> json) {
    return ChatResult(
      success: json['success'] ?? false,
      sessionId: json['session_id'] ?? '',
      reply: json['reply'] ?? '',
      turn: json['turn'] ?? 0,
      error: json['error'],
    );
  }
}

class HealthStatus {
  final String status;
  final String device;
  final Map<String, bool> modelsLoaded;
  final String timestamp;

  HealthStatus({
    required this.status,
    required this.device,
    required this.modelsLoaded,
    required this.timestamp,
  });

  factory HealthStatus.fromJson(Map<String, dynamic> json) {
    return HealthStatus(
      status: json['status'] ?? 'unknown',
      device: json['device'] ?? 'unknown',
      modelsLoaded: Map<String, bool>.from(json['models_loaded'] ?? {}),
      timestamp: json['timestamp'] ?? '',
    );
  }
}

// ============================================================================
// EXCEPTIONS
// ============================================================================

class APIException implements Exception {
  final String message;
  final int? statusCode;
  final String? responseBody;

  APIException(
    this.message, {
    this.statusCode,
    this.responseBody,
  });

  @override
  String toString() => 'APIException: $message${statusCode != null ? ' (HTTP $statusCode)' : ''}';
}

// ============================================================================
// CLIENT
// ============================================================================

class LectureServiceClient {
  final String baseUrl;
  final Duration timeout;
  final Dio _dio;

  LectureServiceClient(
    this.baseUrl, {
    this.timeout = const Duration(minutes: 10),
  }) : _dio = Dio(
    BaseOptions(
      baseUrl: baseUrl,
      connectTimeout: const Duration(seconds: 30),
      receiveTimeout: const Duration(minutes: 10),
      contentType: 'application/json',
    ),
  ) {
    // Add error interceptor
    _dio.interceptors.add(
      InterceptorsWrapper(
        onError: (error, handler) {
          print('API Error: ${error.message}');
          return handler.next(error);
        },
      ),
    );
  }

  /// Health check - verify server is running
  Future<HealthStatus> health() async {
    try {
      final response = await _dio.get('/health');
      return HealthStatus.fromJson(response.data);
    } on DioException catch (e) {
      throw APIException(
        'Health check failed',
        statusCode: e.response?.statusCode,
        responseBody: e.response?.data.toString(),
      );
    }
  }

  /// Transcribe YouTube video
  /// 
  /// Args:
  ///   url: YouTube video URL
  ///   language: Language code or 'auto' for auto-detect
  /// 
  /// Returns:
  ///   TranscribeResult with transcript text
  Future<TranscribeResult> transcribe({
    required String url,
    String language = 'auto',
  }) async {
    try {
      final response = await _dio.post(
        '/transcribe',
        data: {
          'url': url,
          'language': language,
        },
      );
      return TranscribeResult.fromJson(response.data);
    } on DioException catch (e) {
      throw APIException(
        'Transcription failed',
        statusCode: e.response?.statusCode,
        responseBody: e.response?.data.toString(),
      );
    }
  }

  /// Generate summary from text
  /// 
  /// Args:
  ///   text: Input text to summarize
  ///   maxLength: Maximum summary length in tokens
  /// 
  /// Returns:
  ///   SummaryResult with summary text
  Future<SummaryResult> summarize({
    required String text,
    int maxLength = 500,
  }) async {
    try {
      final response = await _dio.post(
        '/summarize',
        data: {
          'text': text,
          'max_length': maxLength,
        },
      );
      return SummaryResult.fromJson(response.data);
    } on DioException catch (e) {
      throw APIException(
        'Summarization failed',
        statusCode: e.response?.statusCode,
        responseBody: e.response?.data.toString(),
      );
    }
  }

  /// Generate flashcards from text
  /// 
  /// Args:
  ///   text: Input text for flashcard generation
  ///   numCards: Number of flashcards to generate
  /// 
  /// Returns:
  ///   FlashcardsResult with list of flashcards
  Future<FlashcardsResult> generateFlashcards({
    required String text,
    int numCards = 10,
  }) async {
    try {
      final response = await _dio.post(
        '/flashcards',
        data: {
          'text': text,
          'num_cards': numCards,
        },
      );
      return FlashcardsResult.fromJson(response.data);
    } on DioException catch (e) {
      throw APIException(
        'Flashcard generation failed',
        statusCode: e.response?.statusCode,
        responseBody: e.response?.data.toString(),
      );
    }
  }

  /// Generate mindmap from text
  /// 
  /// Args:
  ///   text: Input text for mindmap generation
  /// 
  /// Returns:
  ///   MindmapResult with hierarchical mindmap structure
  Future<MindmapResult> generateMindmap({
    required String text,
  }) async {
    try {
      final response = await _dio.post(
        '/mindmap',
        data: {
          'text': text,
        },
      );
      return MindmapResult.fromJson(response.data);
    } on DioException catch (e) {
      throw APIException(
        'Mindmap generation failed',
        statusCode: e.response?.statusCode,
        responseBody: e.response?.data.toString(),
      );
    }
  }

  /// RAG query - semantic search + LLM generation
  /// 
  /// Args:
  ///   query: Natural language query
  ///   topK: Number of relevant chunks to retrieve
  ///   knowledgeSources: Optional list of knowledge source files
  /// 
  /// Returns:
  ///   RAGResult with answer and context
  Future<RAGResult> ragQuery({
    required String query,
    int topK = 4,
    List<String>? knowledgeSources,
  }) async {
    try {
      final response = await _dio.post(
        '/rag_query',
        data: {
          'query': query,
          'top_k': topK,
          if (knowledgeSources != null) 'knowledge_sources': knowledgeSources,
        },
      );
      return RAGResult.fromJson(response.data);
    } on DioException catch (e) {
      throw APIException(
        'RAG query failed',
        statusCode: e.response?.statusCode,
        responseBody: e.response?.data.toString(),
      );
    }
  }

  /// Chat - stateful conversation
  /// 
  /// Args:
  ///   message: User message
  ///   sessionId: Session ID for stateful chat (auto-generated if not provided)
  /// 
  /// Returns:
  ///   ChatResult with assistant reply and session info
  Future<ChatResult> chat({
    required String message,
    String? sessionId,
  }) async {
    try {
      final response = await _dio.post(
        '/chat',
        data: {
          'message': message,
          if (sessionId != null) 'session_id': sessionId,
        },
      );
      return ChatResult.fromJson(response.data);
    } on DioException catch (e) {
      throw APIException(
        'Chat failed',
        statusCode: e.response?.statusCode,
        responseBody: e.response?.data.toString(),
      );
    }
  }

  void close() {
    _dio.close();
  }
}

// ============================================================================
// EXAMPLE USAGE WIDGET
// ============================================================================

/// Example Flutter widget demonstrating API usage
/// 
/// Add to your app to test the client:
/// 
/// ```dart
/// void main() {
///   runApp(const LectureAPIExample());
/// }
/// 
/// class LectureAPIExample extends StatelessWidget {
///   const LectureAPIExample({Key? key}) : super(key: key);
/// 
///   @override
///   Widget build(BuildContext context) {
///     return MaterialApp(
///       home: LectureAPIDemo(),
///     );
///   }
/// }
/// 
/// class LectureAPIDemo extends StatefulWidget {
///   @override
///   State<LectureAPIDemo> createState() => _LectureAPIDemoState();
/// }
/// 
/// class _LectureAPIDemoState extends State<LectureAPIDemo> {
///   late LectureServiceClient client;
///   final urlController = TextEditingController();
///   String status = 'Ready';
///   List<Flashcard> flashcards = [];
///   bool isLoading = false;
/// 
///   @override
///   void initState() {
///     super.initState();
///     client = LectureServiceClient('http://your-api-url.com');
///     checkHealth();
///   }
/// 
///   Future<void> checkHealth() async {
///     try {
///       final health = await client.health();
///       setState(() {
///         status = 'Server healthy (${health.device})';
///       });
///     } catch (e) {
///       setState(() {
///         status = 'Server offline: $e';
///       });
///     }
///   }
/// 
///   Future<void> transcribeVideo() async {
///     setState(() => isLoading = true);
///     try {
///       final result = await client.transcribe(url: urlController.text);
///       if (result.success) {
///         setState(() {
///           status = 'Transcribed: ${result.transcript.length} chars';
///         });
///         
///         // Generate flashcards from transcript
///         await generateFlashcards(result.transcript);
///       }
///     } catch (e) {
///       setState(() {
///         status = 'Error: $e';
///       });
///     } finally {
///       setState(() => isLoading = false);
///     }
///   }
/// 
///   Future<void> generateFlashcards(String text) async {
///     try {
///       final result = await client.generateFlashcards(
///         text: text,
///         numCards: 5,
///       );
///       if (result.success) {
///         setState(() {
///           flashcards = result.flashcards;
///         });
///       }
///     } catch (e) {
///       print('Error: $e');
///     }
///   }
/// 
///   @override
///   Widget build(BuildContext context) {
///     return Scaffold(
///       appBar: AppBar(title: const Text('Lecture API Demo')),
///       body: Padding(
///         padding: const EdgeInsets.all(16.0),
///         child: Column(
///           crossAxisAlignment: CrossAxisAlignment.start,
///           children: [
///             Text(status),
///             const SizedBox(height: 16),
///             TextField(
///               controller: urlController,
///               decoration: const InputDecoration(
///                 hintText: 'YouTube URL',
///                 border: OutlineInputBorder(),
///               ),
///             ),
///             const SizedBox(height: 8),
///             ElevatedButton(
///               onPressed: isLoading ? null : transcribeVideo,
///               child: const Text('Transcribe & Generate Flashcards'),
///             ),
///             const SizedBox(height: 16),
///             Expanded(
///               child: ListView.builder(
///                 itemCount: flashcards.length,
///                 itemBuilder: (context, index) {
///                   final card = flashcards[index];
///                   return Card(
///                     child: ListTile(
///                       title: Text(card.question),
///                       subtitle: Text(card.answer),
///                     ),
///                   );
///                 },
///               ),
///             ),
///           ],
///         ),
///       ),
///     );
///   }
/// 
///   @override
///   void dispose() {
///     client.close();
///     super.dispose();
///   }
/// }
/// ```
