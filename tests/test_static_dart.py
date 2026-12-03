"""Dart / Flutter scanning: structure, widget tree, navigation, HTTP."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from evariste.scanner.engine import Graph, scan

pytest.importorskip("tree_sitter_dart")


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")


_APP = {
    "app/lib/api/paths.dart": """
        const String kBaseUrl = 'https://api.example.com';

        class ApiPaths {
          static const String profiles = '/payment/profiles';
          static const String orders = '/orders';
        }
    """,
    "app/lib/api/api_client.dart": """
        import 'package:dio/dio.dart';
        import 'paths.dart';

        class ApiClient {
          final Dio _dio = Dio();

          Future<Response> fetch(String path) => _dio.get(kBaseUrl + path);

          Future<Response> send({required String url, Object? data}) {
            return _dio.post('$kBaseUrl$url', data: data);
          }
        }
    """,
    "app/lib/screens/profiles_page.dart": """
        import 'package:flutter/material.dart';
        import 'package:http/http.dart' as http;
        import '../api/api_client.dart';
        import '../api/paths.dart';
        import '../widgets/profile_card.dart';

        class ProfilesPage extends StatefulWidget {
          const ProfilesPage({super.key});

          @override
          State<ProfilesPage> createState() => _ProfilesPageState();
        }

        class _ProfilesPageState extends State<ProfilesPage> {
          final api = ApiClient();
          int count = 0;

          Future<void> load() async {
            await api.fetch(ApiPaths.profiles);
          }

          Future<void> create(Map<String, dynamic> body) async {
            await api.send(url: ApiPaths.orders, data: body);
          }

          Future<void> health() async {
            await http.get(Uri.parse('$kBaseUrl/health'));
          }

          void openDetail() {
            Navigator.pushNamed(context, '/detail');
          }

          @override
          Widget build(BuildContext context) {
            return Scaffold(
              body: Column(children: [
                ProfileCard(name: 'a', onTap: openDetail),
                const ProfileCard(name: 'b'),
                Text('$count'),
              ]),
            );
          }
        }
    """,
    "app/lib/widgets/profile_card.dart": """
        import 'package:flutter/material.dart';

        class ProfileCard extends StatelessWidget {
          final String name;
          final VoidCallback? onTap;
          const ProfileCard({super.key, required this.name, this.onTap});

          @override
          Widget build(BuildContext context) => ListTile(title: Text(name), onTap: onTap);
        }
    """,
    "app/lib/screens/detail_page.dart": """
        import 'package:flutter/material.dart';

        class DetailPage extends StatelessWidget {
          const DetailPage({super.key});
          @override
          Widget build(BuildContext context) => const Placeholder();
        }
    """,
    "app/lib/router.dart": """
        import 'package:go_router/go_router.dart';
        import 'screens/profiles_page.dart';
        import 'screens/detail_page.dart';

        final router = GoRouter(routes: [
          GoRoute(path: '/', builder: (context, state) => const ProfilesPage()),
          GoRoute(path: '/detail', builder: (context, state) => const DetailPage()),
        ]);
    """,
    "app/lib/state/cart_cubit.dart": """
        class CartCubit extends Cubit<int> {
          CartCubit() : super(0);
          void add() => emit(state + 1);
        }
    """,
}

_BACKEND = """
    from fastapi import FastAPI
    app = FastAPI()

    @app.get("/payment/profiles")
    def list_profiles():
        return []

    @app.post("/orders")
    def create_order():
        return {}

    @app.get("/health")
    def health():
        return {"ok": True}
"""


@pytest.fixture()
def graph(tmp_path: Path) -> Graph:
    for rel, text in _APP.items():
        _write(tmp_path, rel, text)
    _write(tmp_path, "be/main.py", _BACKEND)
    g = Graph()
    scan(str(tmp_path), graph=g)
    return g


def _edges(g: Graph, kind: str) -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in g.edges if e.kind == kind}


STATE = "app.lib.screens.profiles_page._ProfilesPageState"
PAGE = "app.lib.screens.profiles_page.ProfilesPage"
CARD = "app.lib.widgets.profile_card.ProfileCard"
DETAIL = "app.lib.screens.detail_page.DetailPage"


def test_structure_and_flutter_roles(graph: Graph) -> None:
    assert graph.nodes[PAGE].kind == "class"
    assert "flutter_widget" in graph.nodes[PAGE].pattern
    assert "flutter_widget" in graph.nodes[CARD].pattern
    assert "flutter_state" in graph.nodes[STATE].pattern
    assert "flutter_bloc" in graph.nodes["app.lib.state.cart_cubit.CartCubit"].pattern
    assert graph.nodes[f"{STATE}.build"].kind == "function"
    assert graph.nodes[f"{STATE}.build"].decorators == ["override"]
    assert (STATE, f"{STATE}.load") in _edges(graph, "contains")


def test_widget_tree_and_state_link(graph: Graph) -> None:
    calls = _edges(graph, "call")
    assert (f"{PAGE}.createState", STATE) in calls
    assert (f"{STATE}.build", CARD) in calls
    # Framework widgets are not in the graph, so they leave no edge.
    assert not any(t.endswith(".Scaffold") for _, t in calls)


def test_routes_and_navigation(graph: Graph) -> None:
    assert "route:/detail" in graph.nodes[DETAIL].decorators
    assert "route:/" in graph.nodes[PAGE].decorators
    assert (f"{STATE}.openDetail", DETAIL) in _edges(graph, "navigates")


def test_http_through_wrappers_and_constants(graph: Graph) -> None:
    load = graph.nodes[f"{STATE}.load"].http_calls
    assert load and load[0]["url"] == "/payment/profiles"
    assert load[0]["method"] == "GET"
    create = graph.nodes[f"{STATE}.create"].http_calls
    assert create and create[0]["url"] == "/orders"
    assert create[0]["method"] == "POST"
    health = graph.nodes[f"{STATE}.health"].http_calls
    assert health and health[0]["url"] == "https://api.example.com/health"
    # The wrapper methods themselves are not calls to "https://…{}".
    assert not graph.nodes["app.lib.api.api_client.ApiClient.fetch"].http_calls


def test_compass_style_app(tmp_path: Path) -> None:
    """Shapes from flutter/samples compass_app: route constants built
    from other constants, nested relative GoRoutes, dart:io HttpClient
    with the path as third argument, typed repository fields."""
    _write(tmp_path, "lib/routes.dart", """
        abstract final class Routes {
          static const home = '/';
          static const booking = '/$bookingRelative';
          static const bookingRelative = 'booking';
        }
    """)
    _write(tmp_path, "lib/router.dart", """
        final router = GoRouter(routes: [
          GoRoute(
            path: Routes.home,
            builder: (context, state) {
              final vm = HomeViewModel(repo: context.read());
              return HomeScreen(viewModel: vm);
            },
            routes: [
              GoRoute(
                path: Routes.bookingRelative,
                builder: (c, s) => BookingScreen(),
                routes: [GoRoute(path: ':id', builder: (c, s) => BookingScreen())],
              ),
            ],
          ),
        ]);
    """)
    _write(tmp_path, "lib/screens.dart", """
        class HomeScreen extends StatelessWidget {
          final HomeViewModel viewModel;
          HomeScreen({required this.viewModel});
          void open(int id) => context.push('${Routes.booking}/$id');
          Widget build(BuildContext context) => Text('x');
        }
        class BookingScreen extends StatelessWidget {
          Widget build(BuildContext context) => Text('b');
        }
        class HomeViewModel extends ChangeNotifier {
          HomeViewModel({required BookingRepository repo}) : _repo = repo;
          final BookingRepository _repo;
          Future<void> load() async { await _repo.list(); }
        }
        abstract class BookingRepository { Future<void> list(); }
        class OtherRepository { Future<void> list() async {} }
    """)
    _write(tmp_path, "lib/api.dart", """
        class ApiClient {
          final HttpClient Function() _factory;
          Future<void> getBooking(int id) async {
            final client = _factory();
            final request = await client.get(_host, _port, '/booking/$id');
          }
        }
    """)
    g = Graph()
    scan(str(tmp_path), graph=g)
    home = "lib.screens.HomeScreen"
    booking = "lib.screens.BookingScreen"
    assert "route:/" in g.nodes[home].decorators
    assert {"route:/booking", "route:/booking/:id"} <= set(g.nodes[booking].decorators)
    assert (f"{home}.open", booking) in _edges(g, "navigates")
    assert ("lib.screens.HomeViewModel.load", "lib.screens.BookingRepository.list") in _edges(g, "call")
    call = g.nodes["lib.api.ApiClient.getBooking"].http_calls[0]
    assert (call["method"], call["url"]) == ("GET", "/booking/{}")


def test_local_url_variable_shadows_global(tmp_path: Path) -> None:
    """``var url = urlApi + logeo`` must not resolve to a global ``url``."""
    _write(tmp_path, "lib/global.dart", """
        String urlApi = "http://bk.example.com/api/";
        String url = "http://bk.example.com/";
    """)
    _write(tmp_path, "lib/login.dart", """
        class LoginRequest {
          static String logeo = "account/login";
          Future<void> login() async {
            var url = urlApi + logeo;
            await http.post(url, body: {});
          }
        }
    """)
    g = Graph()
    scan(str(tmp_path), graph=g)
    call = g.nodes["lib.login.LoginRequest.login"].http_calls[0]
    assert (call["method"], call["url"]) == ("POST", "http://bk.example.com/api/account/login")


def test_links_to_backend(graph: Graph) -> None:
    http = _edges(graph, "calls_http")
    assert (f"{STATE}.load", "be.main.list_profiles") in http
    assert (f"{STATE}.create", "be.main.create_order") in http
    assert (f"{STATE}.health", "be.main.health") in http
